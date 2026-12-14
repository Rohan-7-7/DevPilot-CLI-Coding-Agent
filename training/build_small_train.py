import argparse
import json
from pathlib import Path


PUBLIC_DATASET_PREFIX = "Crownelius/Agentic-SFT-1000x@"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    return rows


def prompt_key(row: dict, path: Path, index: int) -> str:
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 3
        or any(not isinstance(message, dict) for message in messages)
        or [message.get("role") for message in messages]
        != ["system", "user", "assistant"]
        or any(
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in messages
        )
    ):
        raise ValueError(
            f"{path}: row {index + 1}: expected non-empty system, user, "
            "and assistant messages"
        )
    return " ".join(messages[1]["content"].split()).casefold()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine curated DevPilot examples with the cleaned small subset."
    )
    parser.add_argument(
        "--combined",
        type=Path,
        default=Path("training/data/train_combined.jsonl"),
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=Path("training/data/agentic_sft_small.jsonl"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("training/data/test.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training/data/train_small_combined.jsonl"),
    )
    args = parser.parse_args()

    existing_combined = read_jsonl(args.combined)
    curated = [
        row
        for row in existing_combined
        if not str(row.get("source", "")).startswith(PUBLIC_DATASET_PREFIX)
    ]
    if not curated:
        raise ValueError(f"No curated examples found in {args.combined}")

    subset = read_jsonl(args.subset)
    test = read_jsonl(args.test)
    combined = curated + subset

    seen_prompts = set()
    test_prompts = {
        prompt_key(row, args.test, index)
        for index, row in enumerate(test)
    }
    for index, row in enumerate(combined):
        key = prompt_key(row, args.output, index)
        if key in seen_prompts:
            raise ValueError(
                f"Duplicate prompt in combined training data at row {index + 1}"
            )
        if key in test_prompts:
            raise ValueError(
                f"Training prompt overlaps held-out test data at row {index + 1}"
            )
        seen_prompts.add(key)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        for row in combined:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_path.replace(args.output)

    print(f"Curated DevPilot examples: {len(curated)}")
    print(f"Clean website examples: {len(subset)}")
    print(f"Total training examples: {len(combined)}")
    print(f"Held-out test examples: {len(test)}")
    print(f"Training file: {args.output}")


if __name__ == "__main__":
    main()
