import argparse
import json
import re
from pathlib import Path


DATASET_ID = "Crownelius/Agentic-SFT-1000x"
DATASET_REVISION = "1187a912ecae9cb3f0c80863019dcc30cd40085a"
SYSTEM_PROMPT = (
    "You are a helpful coding assistant. Answer the user's programming request "
    "clearly and provide safe, correct code when appropriate."
)
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
UNCLOSED_THINK = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
THINK_MARKER = re.compile(r"</?think>", re.IGNORECASE)
SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        re.IGNORECASE,
    ),
]
CYBER_RISK_TERMS = re.compile(
    r"\b(?:ransomware|keylogger|phishing|malware|botnet|reverse shell|"
    r"shellcode|credential theft|credential stuffing|credential harvesting|"
    r"data exfiltration|privilege escalation|authentication bypass|"
    r"password cracking|brute[- ]force|exploit|vulnerability)\b",
    re.IGNORECASE,
)


def clean_answer(content: str) -> str:
    content = THINK_BLOCK.sub("", content)
    content = UNCLOSED_THINK.sub("", content)
    return THINK_MARKER.sub("", content).strip()


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def first_turn_example(row: dict) -> dict | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None

    user_prompt = None
    assistant_parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "user":
            if user_prompt is not None:
                break
            if isinstance(content, str) and content.strip():
                user_prompt = content.strip()
        elif role == "assistant" and user_prompt is not None:
            if message.get("tool_calls"):
                continue
            if isinstance(content, str):
                answer = clean_answer(content)
                if answer:
                    assistant_parts.append(answer)

    answer = "\n\n".join(assistant_parts).strip()
    if not user_prompt or not answer:
        return None
    if contains_secret(user_prompt) or contains_secret(answer):
        return None
    if CYBER_RISK_TERMS.search(f"{user_prompt}\n{answer}"):
        return None

    return {
        "source": f"{DATASET_ID}@{DATASET_REVISION} (Apache-2.0)",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the public Agentic-SFT dataset to DevPilot's SFT schema."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("training/data/external/agentic-sft-1000x-openai.jsonl"),
    )
    parser.add_argument(
        "--curated",
        type=Path,
        default=Path("training/data/train.jsonl"),
    )
    parser.add_argument(
        "--external-output",
        type=Path,
        default=Path("training/data/agentic_sft_train.jsonl"),
    )
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=Path("training/data/train_combined.jsonl"),
    )
    args = parser.parse_args()

    external_examples = []
    source_rows = 0
    skipped_rows = 0
    for row in read_jsonl(args.source):
        source_rows += 1
        example = first_turn_example(row)
        if example is None:
            skipped_rows += 1
            continue
        external_examples.append(example)

    curated_examples = list(read_jsonl(args.curated))
    write_jsonl(args.external_output, external_examples)
    write_jsonl(
        args.combined_output,
        curated_examples + external_examples,
    )

    print(f"Source conversations: {source_rows}")
    print(f"Converted first-turn examples: {len(external_examples)}")
    print(f"Skipped conversations: {skipped_rows}")
    print(f"Curated DevPilot examples: {len(curated_examples)}")
    print(f"Combined training examples: {len(curated_examples) + len(external_examples)}")
    print(f"External dataset: {args.external_output}")
    print(f"Combined dataset: {args.combined_output}")


if __name__ == "__main__":
    main()
