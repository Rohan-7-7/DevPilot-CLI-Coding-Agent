import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
MAX_LENGTH = 512


def load_examples(path: Path) -> list[dict]:
    examples = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            messages = example.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 3
                or [message.get("role") for message in messages]
                != ["system", "user", "assistant"]
                or any(not message.get("content", "").strip() for message in messages)
            ):
                raise ValueError(
                    f"{path}:{line_number}: expected non-empty system, user, "
                    "and assistant messages"
                )
            examples.append(example)
    if not examples:
        raise ValueError(f"No training examples found in {path}")
    return examples


def normalize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def score_predictions(predictions: list[str], references: list[str]) -> dict:
    exact = 0
    precisions = []
    recalls = []
    f1s = []

    for prediction, reference in zip(predictions, references, strict=True):
        pred_tokens = normalize(prediction)
        ref_tokens = normalize(reference)
        exact += pred_tokens == ref_tokens
        pred_counts = Counter(pred_tokens)
        ref_counts = Counter(ref_tokens)
        overlap = sum((pred_counts & ref_counts).values())
        precision = overlap / len(pred_tokens) if pred_tokens else 0.0
        recall = overlap / len(ref_tokens) if ref_tokens else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    count = len(references)
    if count == 0:
        raise ValueError("Cannot score an empty evaluation set")
    return {
        "exact_match_accuracy": exact / count,
        "mean_token_precision": sum(precisions) / count,
        "mean_token_recall": sum(recalls) / count,
        "mean_token_f1": sum(f1s) / count,
        "example_count": count,
    }


def generate_answers(model, tokenizer, examples: list[dict]) -> list[str]:
    model.eval()
    answers = []
    for example in examples:
        prompt = example["messages"][:-1]
        input_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                input_ids,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer_tokens = output[0, input_ids.shape[-1] :]
        answers.append(
            tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
        )
    return answers


def evaluate(model, tokenizer, examples: list[dict]) -> tuple[dict, list[str]]:
    predictions = generate_answers(model, tokenizer, examples)
    references = [example["messages"][-1]["content"].strip() for example in examples]
    return score_predictions(predictions, references), predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning and held-out evaluation for DevPilot."
    )
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("devpilot-finetune"))
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than zero")
    if args.max_length <= 0:
        raise ValueError("--max-length must be greater than zero")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for this QLoRA workflow. In Colab, select "
            "Runtime > Change runtime type > T4 GPU, then restart and try again."
        )

    train_examples = load_examples(args.train)
    test_examples = load_examples(args.test)
    train_dataset = Dataset.from_list(train_examples)
    split = train_dataset.train_test_split(test_size=0.15, seed=42)
    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map="auto",
    )
    model.config.use_cache = False

    def tokenize_example(example: dict) -> dict:
        prompt_ids = tokenizer.apply_chat_template(
            example["messages"][:-1],
            tokenize=True,
            add_generation_prompt=True,
            truncation=True,
            max_length=args.max_length,
        )
        encoded = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=True,
            add_generation_prompt=False,
            truncation=True,
            max_length=args.max_length,
        )
        prompt_length = min(len(prompt_ids), len(encoded))
        labels = [-100] * prompt_length + encoded[prompt_length:]
        if not any(label != -100 for label in labels):
            raise ValueError("Example has no assistant tokens after truncation")
        return {
            "input_ids": encoded,
            "attention_mask": [1] * len(encoded),
            "labels": labels,
        }

    tokenized_train = split["train"].map(
        tokenize_example,
        remove_columns=split["train"].column_names,
    )
    tokenized_validation = split["test"].map(
        tokenize_example,
        remove_columns=split["test"].column_names,
    )

    print(f"Base model: {args.model}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Epochs: {args.epochs}; maximum sequence length: {args.max_length} tokens")
    print(
        f"Examples: {len(tokenized_train)} train, "
        f"{len(tokenized_validation)} validation, {len(test_examples)} test"
    )

    print("Evaluating base model on the held-out test questions...")
    baseline_metrics, baseline_predictions = evaluate(
        model, tokenizer, test_examples
    )

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    args.output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        ),
    )
    trainer.train()

    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    print("Evaluating the fine-tuned adapter on the held-out test questions...")
    tuned_metrics, tuned_predictions = evaluate(model, tokenizer, test_examples)
    results = {
        "base_model": args.model,
        "method": "QLoRA (4-bit base with LoRA adapters)",
        "training_examples": len(train_examples),
        "test_examples": len(test_examples),
        "base_model_metrics": baseline_metrics,
        "fine_tuned_metrics": tuned_metrics,
        "notes": (
            "Small exploratory benchmark. Exact match and token overlap are "
            "not semantic measures of open-ended answer quality."
        ),
    }
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    with (args.output / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "reference",
                "base_prediction",
                "fine_tuned_prediction",
            ],
        )
        writer.writeheader()
        for example, base_answer, tuned_answer in zip(
            test_examples,
            baseline_predictions,
            tuned_predictions,
            strict=True,
        ):
            writer.writerow(
                {
                    "question": example["messages"][-2]["content"],
                    "reference": example["messages"][-1]["content"],
                    "base_prediction": base_answer,
                    "fine_tuned_prediction": tuned_answer,
                }
            )

    print(json.dumps(results, indent=2))
    print(f"\nAdapter and evaluation files saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
