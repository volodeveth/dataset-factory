"""
Dataset Factory — Dataset validation, deduplication, and statistics.
Can be used standalone: python validate.py output/my_dataset.json --format alpaca
"""

import json
import argparse
from pathlib import Path
from collections import Counter

from formats import validate_dataset, SCHEMAS


def load_dataset(path: Path) -> list[dict]:
    """Load JSON dataset from file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def deduplicate(dataset: list[dict], fmt: str) -> tuple[list[dict], int]:
    """Remove duplicate entries. Returns (unique_entries, removed_count)."""

    def entry_key(entry: dict) -> str:
        if fmt == "alpaca":
            return f"{entry.get('instruction', '')}|{entry.get('input', '')}"
        elif fmt == "chat":
            msgs = entry.get("messages", [])
            return "|".join(m.get("content", "") for m in msgs)
        elif fmt == "qa":
            return entry.get("question", "")
        elif fmt == "classification":
            return entry.get("text", "")
        return json.dumps(entry, sort_keys=True)

    seen = set()
    unique = []
    for entry in dataset:
        key = entry_key(entry)
        if key not in seen:
            seen.add(key)
            unique.append(entry)

    return unique, len(dataset) - len(unique)


def print_stats(dataset: list[dict], fmt: str):
    """Print dataset statistics."""
    print(f"\n{'=' * 45}")
    print(f"  Dataset Statistics")
    print(f"{'=' * 45}")
    print(f"  Total examples: {len(dataset)}")
    print(f"  Format: {fmt}")

    if not dataset:
        return

    # Label/category distribution (for classification and alpaca with fixed instruction)
    if fmt == "classification":
        labels = Counter(d.get("label", "?") for d in dataset)
        print(f"\n  Label distribution:")
        for label, count in sorted(labels.items()):
            pct = count / len(dataset) * 100
            bar = "#" * int(pct / 2)
            print(f"    {label}: {count} ({pct:.1f}%) {bar}")

    elif fmt == "alpaca":
        outputs = Counter(d.get("output", "?") for d in dataset)
        # Only show distribution if outputs look like labels (short, few unique)
        if len(outputs) <= 20 and all(len(k) < 50 for k in outputs):
            print(f"\n  Output distribution:")
            for label, count in sorted(outputs.items()):
                pct = count / len(dataset) * 100
                bar = "#" * int(pct / 2)
                print(f"    {label}: {count} ({pct:.1f}%) {bar}")

    # Language detection (Cyrillic heuristic)
    def has_cyrillic(text: str) -> bool:
        return any("\u0400" <= c <= "\u04ff" for c in text)

    text_field = {
        "alpaca": "input",
        "chat": None,
        "qa": "question",
        "classification": "text",
    }.get(fmt, "input")

    if text_field:
        cyrillic_count = sum(
            1 for d in dataset if has_cyrillic(d.get(text_field, ""))
        )
        latin_count = len(dataset) - cyrillic_count
        print(f"\n  Language (heuristic):")
        print(f"    Cyrillic: {cyrillic_count} ({cyrillic_count / len(dataset) * 100:.1f}%)")
        print(f"    Latin: {latin_count} ({latin_count / len(dataset) * 100:.1f}%)")

    # Average lengths
    if fmt == "alpaca":
        avg_input = sum(len(d.get("input", "")) for d in dataset) / len(dataset)
        avg_output = sum(len(d.get("output", "")) for d in dataset) / len(dataset)
        print(f"\n  Avg input length: {avg_input:.0f} chars")
        print(f"  Avg output length: {avg_output:.0f} chars")
    elif fmt == "qa":
        avg_q = sum(len(d.get("question", "")) for d in dataset) / len(dataset)
        avg_a = sum(len(d.get("answer", "")) for d in dataset) / len(dataset)
        print(f"\n  Avg question length: {avg_q:.0f} chars")
        print(f"  Avg answer length: {avg_a:.0f} chars")

    print(f"{'=' * 45}")


def run_validation(dataset_path: str, fmt: str, fix: bool = False):
    """Run full validation pipeline on a dataset file."""
    path = Path(dataset_path)
    if not path.exists():
        print(f"File not found: {path}")
        return

    print(f"Loading {path}...")
    dataset = load_dataset(path)
    print(f"Loaded {len(dataset)} entries")

    # Validate format
    valid, errors = validate_dataset(dataset, fmt)
    if errors:
        print(f"\n  {len(errors)} validation errors:")
        for err in errors[:20]:
            print(f"    - {err}")
        if len(errors) > 20:
            print(f"    ... and {len(errors) - 20} more")

    # Deduplicate
    unique, dupes = deduplicate(valid, fmt)
    if dupes:
        print(f"\n  Removed {dupes} duplicates")

    # Stats
    print_stats(unique, fmt)

    # Save fixed version
    if fix and (errors or dupes):
        fixed_path = path.with_stem(f"{path.stem}_clean")
        with open(fixed_path, "w", encoding="utf-8") as f:
            json.dump(unique, f, indent=2, ensure_ascii=False)
        print(f"\n  Cleaned dataset saved to {fixed_path}")

    return unique


def main():
    parser = argparse.ArgumentParser(description="Validate a dataset file")
    parser.add_argument("file", help="Path to dataset JSON file")
    parser.add_argument(
        "--format", "-f",
        choices=list(SCHEMAS.keys()),
        default="alpaca",
        help="Dataset format (default: alpaca)",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Save cleaned version (remove invalid entries and duplicates)",
    )
    args = parser.parse_args()
    run_validation(args.file, args.format, args.fix)


if __name__ == "__main__":
    main()
