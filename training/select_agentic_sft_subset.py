import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


TARGET_SIZE = 200
CATEGORY_SHARES = {
    "debug_testing": 0.15,
    "explanations": 0.05,
    "devops": 0.15,
    "frontend": 0.15,
    "backend_data": 0.20,
    "algorithms": 0.10,
    "scripts_cli": 0.10,
    "ml_data": 0.05,
    "general_coding": 0.05,
}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "build", "create", "for",
    "from", "how", "implement", "in", "into", "is", "it", "of", "on", "or",
    "set", "show", "that", "the", "this", "to", "using", "what", "which",
    "with", "write", "works",
}
CATEGORY_PATTERNS = [
    (
        "explanations",
        re.compile(
            r"\b(?:explain|how .* work|what .* work|what is|difference between|"
            r"compare|overview|concept)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "debug_testing",
        re.compile(
            r"\b(?:debug|bug|error|exception|traceback|tests?|testing|pytest|"
            r"jest|vitest|benchmark|coverage|failing|failure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "devops",
        re.compile(
            r"\b(?:ci/cd|continuous integration|circleci|github actions|gitlab ci|"
            r"docker|kubernetes|deploy(?:ment)?|terraform|ansible|helm|pulumi|"
            r"infrastructure|autoscal\w*|release)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "frontend",
        re.compile(
            r"\b(?:react|next\.js|vue|svelte|astro|remix|tailwind|css|html|"
            r"frontend|front-end|ui|component|responsive|websocket|dashboard|"
            r"form wizard|kanban)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "backend_data",
        re.compile(
            r"\b(?:api|endpoint|database|sql|query|schema|migration|redis|"
            r"postgres|mysql|sqlite|mongodb|dynamodb|webhook|s3|fastapi|django|"
            r"flask|hono|gin|express|authentication|oauth|jwt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algorithms",
        re.compile(
            r"\b(?:algorithm|data structure|sorting|searching|tree|graph|heap|"
            r"hash map|union.find|skip list|red.black|dynamic programming|"
            r"shortest path)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scripts_cli",
        re.compile(
            r"\b(?:script|cli|command.line|automation|automate|dotfiles|"
            r"project scaffolding)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ml_data",
        re.compile(
            r"\b(?:machine learning|neural|model using|tensorflow|pytorch|jax|"
            r"scikit|pandas|csv|parquet|data science|sentiment|image segmentation|"
            r"time series|etl)\b",
            re.IGNORECASE,
        ),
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


def prompt_key(row: dict, path: Path, index: int) -> str:
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 3
        or any(not isinstance(message, dict) for message in messages)
        or messages[1].get("role") != "user"
        or messages[2].get("role") != "assistant"
        or not isinstance(messages[1].get("content"), str)
        or not isinstance(messages[2].get("content"), str)
    ):
        raise ValueError(f"{path}: row {index + 1}: invalid chat example")
    normalized = unicodedata.normalize("NFKC", messages[1]["content"])
    return " ".join(normalized.split()).casefold()


def category_for(prompt: str) -> str:
    for name, pattern in CATEGORY_PATTERNS:
        if pattern.search(prompt):
            return name
    return "general_coding"


def diversity_terms(prompt: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9+#.]+", prompt.casefold()))
    return {term for term in terms if term not in STOP_WORDS and len(term) > 1}


def is_diverse(terms: set[str], selected_terms: list[set[str]]) -> bool:
    for existing in selected_terms:
        union = terms | existing
        if union and len(terms & existing) / len(union) >= 0.78:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a deterministic, topic-balanced SFT subset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("training/data/agentic_sft_clean.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training/data/agentic_sft_small.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    categories: dict[str, list[tuple[str, dict, set[str]]]] = {
        name: [] for name in CATEGORY_SHARES
    }
    seen_prompts = set()
    for index, row in enumerate(rows):
        key = prompt_key(row, args.input, index)
        if key in seen_prompts:
            raise ValueError(f"{args.input}: duplicate normalized prompt at row {index + 1}")
        seen_prompts.add(key)
        category = category_for(row["messages"][1]["content"])
        digest = hashlib.sha256(f"{args.seed}:{key}".encode("utf-8")).hexdigest()
        categories[category].append(
            (digest, row, diversity_terms(row["messages"][1]["content"]))
        )

    quotas = {
        name: round(TARGET_SIZE * share)
        for name, share in CATEGORY_SHARES.items()
    }
    selected: list[tuple[str, dict, set[str]]] = []
    selected_terms: list[set[str]] = []
    selected_keys = set()

    for category, quota in quotas.items():
        candidates = sorted(categories[category], key=lambda item: item[0])
        category_selected = 0
        for require_diversity in (True, False):
            for candidate in candidates:
                digest, row, terms = candidate
                key = prompt_key(row, args.input, 0)
                if key in selected_keys:
                    continue
                if require_diversity and not is_diverse(terms, selected_terms):
                    continue
                selected.append(candidate)
                selected_terms.append(terms)
                selected_keys.add(key)
                category_selected += 1
                if category_selected == quota:
                    break
            if category_selected == quota:
                break

    if len(selected) < TARGET_SIZE:
        remaining = sorted(
            (
                candidate
                for candidates in categories.values()
                for candidate in candidates
                if prompt_key(candidate[1], args.input, 0) not in selected_keys
            ),
            key=lambda item: item[0],
        )
        for candidate in remaining:
            digest, row, terms = candidate
            if is_diverse(terms, selected_terms):
                selected.append(candidate)
                selected_terms.append(terms)
                selected_keys.add(prompt_key(row, args.input, 0))
            if len(selected) == TARGET_SIZE:
                break
        if len(selected) < TARGET_SIZE:
            for candidate in remaining:
                row = candidate[1]
                key = prompt_key(row, args.input, 0)
                if key not in selected_keys:
                    selected.append(candidate)
                    selected_keys.add(key)
                if len(selected) == TARGET_SIZE:
                    break

    selected = sorted(selected, key=lambda item: item[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        for _, row, _ in selected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_path.replace(args.output)

    counts = {}
    for _, row, _ in selected:
        category = category_for(row["messages"][1]["content"])
        counts[category] = counts.get(category, 0) + 1

    print(f"Clean examples available: {len(rows)}")
    print(f"Selected examples: {len(selected)}")
    print(f"Topic counts: {json.dumps(counts, sort_keys=True)}")
    print(f"Seed: {args.seed}")
    print(f"Subset: {args.output}")


if __name__ == "__main__":
    main()
