import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path


SYSTEM_PROMPT = (
    "You are a helpful programming assistant. Follow the user's coding "
    "instruction and provide correct, clear code."
)


def normalize_prompt(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()


def read_examples(path: Path) -> tuple[list[dict], int, int]:
    examples = []
    seen_prompts = set()
    skipped_rows = 0
    duplicate_rows = 0

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")

        columns = {
            name.strip().casefold(): name
            for name in reader.fieldnames
            if name is not None
        }
        missing = {"instruction", "output"} - columns.keys()
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )

        for row in reader:
            instruction = (row.get(columns["instruction"]) or "").strip()
            answer = (row.get(columns["output"]) or "").strip()
            input_column = columns.get("input")
            additional_input = (
                (row.get(input_column) or "").strip() if input_column else ""
            )
            if not instruction or not answer:
                skipped_rows += 1
                continue

            user_prompt = instruction
            if additional_input:
                user_prompt += f"\n\nInput:\n{additional_input}"

            prompt_key = normalize_prompt(user_prompt)
            if prompt_key in seen_prompts:
                duplicate_rows += 1
                continue
            seen_prompts.add(prompt_key)

            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": answer},
                    ]
                }
            )

    if len(examples) < 2:
        raise ValueError(
            f"{path} must contain at least two unique, non-empty examples"
        )
    return examples, skipped_rows, duplicate_rows


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the Kaggle Python Code Instruction CSV into separate "
            "training and test JSONL files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("training/data/external/train.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/data/external/kaggle-code-instructions"),
    )
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-train-examples",
        type=int,
        help=(
            "Keep only this many examples from the training split while "
            "leaving the held-out test split unchanged."
        ),
    )
    args = parser.parse_args()

    if not 0 < args.test_fraction < 1:
        raise ValueError("--test-fraction must be greater than 0 and less than 1")
    if args.max_train_examples is not None and args.max_train_examples < 1:
        raise ValueError("--max-train-examples must be greater than zero")

    examples, skipped_rows, duplicate_rows = read_examples(args.input)
    random.Random(args.seed).shuffle(examples)
    test_count = max(1, round(len(examples) * args.test_fraction))
    if test_count >= len(examples):
        raise ValueError("The split leaves no training examples")

    test_examples = examples[:test_count]
    train_examples = examples[test_count:]
    available_train_count = len(train_examples)
    if (
        args.max_train_examples is not None
        and args.max_train_examples > available_train_count
    ):
        raise ValueError(
            f"--max-train-examples ({args.max_train_examples}) exceeds the "
            f"available training examples ({available_train_count})"
        )
    if args.max_train_examples is not None:
        train_examples = train_examples[: args.max_train_examples]

    write_jsonl(args.output_dir / "train.jsonl", train_examples)
    write_jsonl(args.output_dir / "test.jsonl", test_examples)

    print(f"Unique examples: {len(examples)}")
    print(f"Rows skipped for missing instruction/output: {skipped_rows}")
    print(f"Duplicate instruction rows removed: {duplicate_rows}")
    if args.max_train_examples is not None:
        print(f"Available training examples before limit: {available_train_count}")
    print(f"Kaggle-only training split: {len(train_examples)}")
    print(f"Kaggle-only test split: {len(test_examples)}")
    print(f"Training file: {args.output_dir / 'train.jsonl'}")
    print(f"Test file: {args.output_dir / 'test.jsonl'}")


if __name__ == "__main__":
    main()
