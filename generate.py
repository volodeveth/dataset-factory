"""
Dataset Factory — Main generation pipeline.

Usage:
  python generate.py --init                            # Interactive wizard
  python generate.py --config configs/my_project.yaml  # Run with config
  python generate.py --input raw.txt --format alpaca --prompt prompts/my.txt
"""

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import yaml
from dotenv import load_dotenv

load_dotenv()

from config import (
    INPUT_DIR,
    OUTPUT_DIR,
    PROMPTS_DIR,
    BATCH_SIZE,
    TEMPERATURE,
    DEFAULT_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SUPPORTED_FORMATS,
    PARALLEL_WORKERS,
)
from api import call_llm_json
from formats import validate_dataset, get_format_prompt_hint, SCHEMAS
from validate import deduplicate, print_stats


# ── Text processing ──────────────────────────────────────────────────


def load_text_files(input_path: str) -> str:
    """Load all .txt files from directory or a single file."""
    path = Path(input_path)

    if path.is_file():
        return path.read_text(encoding="utf-8")

    if path.is_dir():
        texts = []
        for f in sorted(path.glob("*.txt")):
            texts.append(f.read_text(encoding="utf-8"))
        if not texts:
            raise FileNotFoundError(f"No .txt files found in {path}")
        return "\n\n---\n\n".join(texts)

    raise FileNotFoundError(f"Input not found: {path}")


def clean_text(text: str) -> str:
    """Normalize whitespace and remove duplicate paragraphs."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    paragraphs = text.split("\n\n")
    seen = set()
    unique = []
    for p in paragraphs:
        normalized = p.strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(p.strip())

    return "\n\n".join(unique)


def split_into_chunks(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into overlapping chunks, breaking at sentence boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if end < len(text):
            for sep in [".\n", ". ", "!\n", "! ", "?\n", "? ", "\n\n", "\n"]:
                last = chunk.rfind(sep)
                if last > chunk_size // 2:
                    end = start + last + len(sep)
                    chunk = text[start:end]
                    break

        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if len(c) > 30]


# ── Generation pipeline ──────────────────────────────────────────────

# Recommended batch sizes per format (chat is verbose, needs smaller batches)
FORMAT_BATCH = {
    "alpaca": 15,
    "qa": 15,
    "classification": 20,
    "chat": 5,
}


def build_user_message(chunk: str, batch_size: int) -> str:
    """Build the user message with the source material chunk."""
    return (
        f"Source material:\n"
        f"---\n{chunk}\n---\n\n"
        f"Generate exactly {batch_size} diverse training examples from this material."
    )


def generate_dataset(cfg: dict) -> list[dict]:
    """Main generation pipeline: load text -> chunk -> call LLM -> collect results."""

    fmt = cfg.get("format", "alpaca")
    model = cfg.get("model", DEFAULT_MODEL)
    batch_size = cfg.get("batch_size", BATCH_SIZE)
    temperature = cfg.get("temperature", TEMPERATURE)
    total_target = cfg.get("total_examples", 500)
    chunk_size = cfg.get("chunk_size", CHUNK_SIZE)
    chunk_overlap = cfg.get("chunk_overlap", CHUNK_OVERLAP)
    prompt_file = cfg.get("prompt_file", "")
    input_path = cfg.get("input_dir", str(INPUT_DIR))
    workers = cfg.get("parallel_workers", PARALLEL_WORKERS)

    # Auto-adjust batch size for format
    recommended = FORMAT_BATCH.get(fmt, 10)
    if batch_size > recommended:
        batch_size = recommended
        print(f"  Batch size adjusted to {batch_size} for {fmt} format")

    # Load system prompt
    if prompt_file and Path(prompt_file).exists():
        system_prompt = Path(prompt_file).read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(
            f"Prompt file not found: {prompt_file}\n"
            f"Run 'python generate.py --init' to create one."
        )

    # Append format hint to system prompt
    system_prompt += f"\n\n{get_format_prompt_hint(fmt)}"

    # Load and process input text
    print("\n[1/4] Loading input text...")
    raw_text = load_text_files(input_path)
    print(f"  Loaded {len(raw_text)} characters")

    print("[2/4] Cleaning and chunking...")
    clean = clean_text(raw_text)
    chunks = split_into_chunks(clean, chunk_size, chunk_overlap)
    print(f"  {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")

    calls_needed = math.ceil(total_target / batch_size)
    print(f"  Target: {total_target} examples -> {calls_needed} API calls x {batch_size} per call")

    # Generate with parallel workers + incremental save
    print(f"\n[3/4] Generating via {model} ({workers} parallel workers)...")

    dataset = []
    errors = 0
    completed = 0
    lock = Lock()
    start_time = time.time()

    # Incremental save path
    output_file = cfg.get("output_file", "output/dataset.json")
    partial_path = Path(output_file).with_suffix(".partial.json")
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_partial():
        """Save intermediate results (called under lock)."""
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False)

    def _do_call(call_idx: int) -> tuple[list[dict], list[str]]:
        """Single API call in thread pool."""
        chunk_idx = call_idx % len(chunks)
        chunk = chunks[chunk_idx]
        batch = call_llm_json(
            system_prompt=system_prompt,
            user_message=build_user_message(chunk, batch_size),
            model=model,
            temperature=temperature,
        )
        valid, errs = validate_dataset(batch, fmt)
        return valid, errs

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        next_call = 0

        # Submit initial batch of work
        for _ in range(min(workers, calls_needed)):
            futures[pool.submit(_do_call, next_call)] = next_call
            next_call += 1

        while futures:
            for future in as_completed(futures):
                futures.pop(future)
                completed += 1

                try:
                    valid, errs = future.result()
                    with lock:
                        dataset.extend(valid)
                        if errs:
                            errors += len(errs)
                        # Save every 10 completions
                        if completed % 10 == 0:
                            _save_partial()
                    status = f"+{len(valid)}"
                    if errs:
                        status += f" ({len(errs)} invalid)"
                except Exception as e:
                    errors += 1
                    status = f"ERR: {str(e)[:80]}"

                elapsed = time.time() - start_time
                rate = len(dataset) / elapsed if elapsed > 0 else 0
                eta = (total_target - len(dataset)) / rate if rate > 0 else 0
                print(
                    f"  [{completed}/{calls_needed}] {status}"
                    f"  |  total: {len(dataset)}"
                    f"  |  {rate:.1f} ex/s"
                    f"  |  ETA: {eta:.0f}s"
                )

                # Enough?
                if len(dataset) >= total_target:
                    for f in futures:
                        f.cancel()
                    futures.clear()
                    print(f"  Reached target ({len(dataset)} >= {total_target})")
                    break

                # Submit next
                if next_call < calls_needed:
                    futures[pool.submit(_do_call, next_call)] = next_call
                    next_call += 1

                break  # Re-enter as_completed with updated futures

    # Cleanup partial
    if partial_path.exists():
        partial_path.unlink()

    # Post-process
    elapsed = time.time() - start_time
    print(f"\n[4/4] Post-processing... (generated in {elapsed:.1f}s)")
    dataset, dupes = deduplicate(dataset, fmt)
    if dupes:
        print(f"  Removed {dupes} duplicates")

    if len(dataset) > total_target:
        dataset = dataset[:total_target]
        print(f"  Trimmed to {total_target} examples")

    if errors:
        print(f"  WARNING: {errors} errors during generation")

    return dataset


# ── Config loading ───────────────────────────────────────────────────


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_from_args(args) -> dict:
    """Build config dict from CLI arguments."""
    return {
        "format": args.format,
        "model": args.model,
        "batch_size": args.batch,
        "temperature": args.temperature,
        "total_examples": args.total,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "prompt_file": args.prompt,
        "input_dir": args.input,
        "output_file": args.output,
        "parallel_workers": args.workers,
    }


# ── Entry point ──────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Dataset Factory -- generate training datasets with LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python generate.py --init\n"
            "  python generate.py --config configs/my_project.yaml\n"
            "  python generate.py --input data.txt --format qa --prompt prompts/qa.txt\n"
        ),
    )

    parser.add_argument("--init", action="store_true", help="Run interactive setup wizard")
    parser.add_argument("--config", "-c", help="Path to YAML config file")

    # Direct CLI args
    parser.add_argument("--input", "-i", default=str(INPUT_DIR), help="Input .txt file or directory")
    parser.add_argument("--output", "-o", default="output/dataset.json", help="Output JSON file")
    parser.add_argument("--format", "-f", choices=SUPPORTED_FORMATS, default="alpaca")
    parser.add_argument("--prompt", "-p", help="Path to system prompt file")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL, help="OpenRouter model ID")
    parser.add_argument("--batch", "-b", type=int, default=BATCH_SIZE, help="Examples per API call")
    parser.add_argument("--total", "-t", type=int, default=500, help="Target total examples")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--workers", "-w", type=int, default=PARALLEL_WORKERS, help="Parallel API calls")
    parser.add_argument("--append", action="store_true", help="Append to existing output file")

    args = parser.parse_args()

    # Wizard mode
    if args.init:
        from wizard import run_wizard
        run_wizard()
        return

    # Load config
    if args.config:
        cfg = load_config(args.config)
        print(f"Loaded config: {args.config}")
        print(f"  Project: {cfg.get('project_name', '?')}")
        print(f"  Format: {cfg.get('format', '?')}")
        print(f"  Model: {cfg.get('model', '?')}")
    else:
        if not args.prompt:
            parser.error("--prompt is required when not using --config. Or run --init first.")
        cfg = config_from_args(args)

    # CLI overrides for workers
    if args.workers != PARALLEL_WORKERS:
        cfg["parallel_workers"] = args.workers

    # Run
    print("\n" + "=" * 55)
    print("  DATASET FACTORY -- Generation")
    print("=" * 55)

    dataset = generate_dataset(cfg)

    if not dataset:
        print("\nNo examples generated. Check your prompt and input files.")
        sys.exit(1)

    # Handle append mode
    output_path = Path(cfg["output_file"])
    if args.append and output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        dataset = existing + dataset
        dataset, dupes = deduplicate(dataset, cfg.get("format", "alpaca"))
        if dupes:
            print(f"  Removed {dupes} duplicates after merge")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nDataset saved to {output_path}")

    # Stats
    print_stats(dataset, cfg.get("format", "alpaca"))

    # Preview
    print("\n--- Sample entries ---")
    import random
    samples = random.sample(dataset, min(3, len(dataset)))
    for s in samples:
        print(json.dumps(s, ensure_ascii=False, indent=2)[:300])
        print()

    print("Done!")


if __name__ == "__main__":
    main()
