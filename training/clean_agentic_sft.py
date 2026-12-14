import argparse
import json
import re
import unicodedata
from pathlib import Path


TOOL_TRACE = re.compile(
    r"<\s*/?\s*(?:tool(?:[_:-][a-z0-9_-]+)?|invoke\b|"
    r"function(?:\s*=|\s*>)|parameter\s*=|"
    r"(?:bash|write(?:file)?|read(?:file)?|edit(?:file)?|execute|command)\s*>)"
    r"|<\|im_",
    re.IGNORECASE,
)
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


def get_messages(row: dict, path: Path, index: int) -> tuple[str, str]:
    messages = row.get("messages")
    expected_roles = ["system", "user", "assistant"]
    if (
        not isinstance(messages, list)
        or [message.get("role") for message in messages if isinstance(message, dict)]
        != expected_roles
        or len(messages) != len(expected_roles)
        or any(not isinstance(message, dict) for message in messages)
    ):
        raise ValueError(
            f"{path}: row {index + 1}: expected system, user, and assistant messages"
        )

    user = messages[1].get("content")
    assistant = messages[2].get("content")
    if (
        not isinstance(user, str)
        or not user.strip()
        or not isinstance(assistant, str)
        or not assistant.strip()
    ):
        raise ValueError(
            f"{path}: row {index + 1}: user and assistant content must be non-empty"
        )
    return user.strip(), assistant.strip()


def prompt_key(prompt: str) -> str:
    normalized = unicodedata.normalize("NFKC", prompt)
    return " ".join(normalized.split()).casefold()


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove tool-trace answers and duplicate prompts from prepared SFT data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("training/data/agentic_sft_train.jsonl"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("training/data/test.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training/data/agentic_sft_clean.jsonl"),
    )
    args = parser.parse_args()

    source_rows = read_jsonl(args.input)
    test_keys = {
        prompt_key(get_messages(row, args.test, index)[0])
        for index, row in enumerate(read_jsonl(args.test))
    }

    by_prompt: dict[str, list[tuple[int, dict, str, str]]] = {}
    tool_trace_rows = 0
    secret_rows = 0
    test_overlap_rows = 0

    for index, row in enumerate(source_rows):
        user, assistant = get_messages(row, args.input, index)
        if contains_secret(f"{user}\n{assistant}"):
            secret_rows += 1
            continue
        if TOOL_TRACE.search(assistant):
            tool_trace_rows += 1
            continue

        key = prompt_key(user)
        if key in test_keys:
            test_overlap_rows += 1
            continue

        by_prompt.setdefault(key, []).append((index, row, user, assistant))

    # Prefer the shortest clean response to reduce repeated, overly verbose answers.
    selected = [
        min(candidates, key=lambda item: (len(item[3]), item[0]))[1]
        for candidates in by_prompt.values()
    ]
    selected.sort(
        key=lambda row: prompt_key(row["messages"][1]["content"])
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        for row in selected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_path.replace(args.output)

    print(f"Input rows: {len(source_rows)}")
    print(f"Rows removed for tool traces: {tool_trace_rows}")
    print(f"Rows removed for credential-like content: {secret_rows}")
    print(f"Rows removed for held-out test overlap: {test_overlap_rows}")
    print(f"Unique prompts retained: {len(selected)}")
    print(f"Duplicate prompt rows removed: {len(source_rows) - tool_trace_rows - secret_rows - test_overlap_rows - len(selected)}")
    print(f"Clean dataset: {args.output}")


if __name__ == "__main__":
    main()
