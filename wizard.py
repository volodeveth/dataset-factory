"""
Dataset Factory — Interactive wizard for creating project configs.
Run: python generate.py --init
"""

import yaml
from pathlib import Path

from config import (
    CONFIGS_DIR,
    PROMPTS_DIR,
    INPUT_DIR,
    DEFAULT_MODEL,
    SUPPORTED_FORMATS,
    BATCH_SIZE,
    TEMPERATURE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from formats import SCHEMAS, get_format_description


def ask(prompt: str, default: str = "") -> str:
    """Ask user for input with optional default."""
    suffix = f" [{default}]" if default else ""
    result = input(f"{prompt}{suffix}: ").strip()
    return result if result else default


def ask_int(prompt: str, default: int, min_val: int = 1, max_val: int = 99999) -> int:
    """Ask for an integer with validation."""
    while True:
        raw = ask(prompt, str(default))
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  Must be between {min_val} and {max_val}.")
        except ValueError:
            print(f"  Enter a number (e.g., {default}).")


def ask_float(prompt: str, default: float, min_val: float = 0.0, max_val: float = 2.0) -> float:
    """Ask for a float with validation."""
    while True:
        raw = ask(prompt, str(default))
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  Must be between {min_val} and {max_val}.")
        except ValueError:
            print(f"  Enter a number (e.g., {default}).")


def ask_choice(prompt: str, options: list[str], default: str = "", descriptions: list[str] | None = None) -> str:
    """Ask user to pick from a list."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        marker = " (default)" if opt == default else ""
        desc = f" — {descriptions[i-1]}" if descriptions else ""
        print(f"  {i}. {opt}{marker}{desc}")

    while True:
        choice = input(f"Choose [1-{len(options)}]: ").strip()
        if not choice and default:
            return default
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(options):
                return options[idx]
        except ValueError:
            if choice in options:
                return choice
        print(f"  Invalid choice. Enter 1-{len(options)}.")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    """Ask yes/no question."""
    suffix = "[Y/n]" if default else "[y/N]"
    result = input(f"{prompt} {suffix}: ").strip().lower()
    if not result:
        return default
    return result in ("y", "yes", "так", "т")


def run_wizard() -> Path:
    """Run interactive wizard and save config to YAML file."""

    print("=" * 55)
    print("  DATASET FACTORY — Project Setup Wizard")
    print("=" * 55)

    # 1. Project name
    project_name = ask("\nProject name (used for config filename)", "my_dataset")
    project_name = project_name.replace(" ", "_").lower()

    # 2. What are you training?
    print("\n--- What are you training? ---")
    print("  Describe the model and its task so the LLM knows")
    print("  what kind of examples to generate.")
    print("  Examples:")
    print("    'intent router for multi-agent system'")
    print("    'customer support chatbot'")
    print("    'code review assistant'")
    print("    'product description generator'")
    model_description = ask("Your model/task")

    # 3. Output format
    fmt = ask_choice(
        "Output dataset format:",
        SUPPORTED_FORMATS,
        default="alpaca",
        descriptions=[
            "instruction/input/output — universal, works with most training tools",
            "multi-turn conversations — for chatbot fine-tuning",
            "question/answer pairs — for knowledge and QA models",
            "text + label — for classifiers, routers, sentiment",
        ],
    )
    print(f"  > {get_format_description(fmt)}")

    # 4. Format-specific settings
    extra = {}
    if fmt == "classification":
        print("\n  List all classification labels.")
        print("  Example: POSITIVE, NEGATIVE, NEUTRAL")
        labels_str = ask("Labels (comma-separated)")
        extra["labels"] = [l.strip() for l in labels_str.split(",") if l.strip()]
        extra["instruction"] = ask(
            "Classification instruction",
            f"Classify the text: {', '.join(extra['labels'])}",
        )
    elif fmt == "alpaca":
        print("\n  If all examples share one instruction, enter it here.")
        print("  Leave empty to let the LLM vary instructions per example.")
        custom_instruction = ask("Default instruction (or empty)", "")
        if custom_instruction:
            extra["instruction"] = custom_instruction

    # 5. Language
    language = ask_choice(
        "Dataset language:",
        [
            "English",
            "Other language (specify next)",
            "Mixed (specify ratio next)",
        ],
        default="English",
    )
    if language == "Other language (specify next)":
        language = ask("Enter language name (e.g., Ukrainian, Spanish, German)")
    elif language == "Mixed (specify ratio next)":
        print("  Example: '80% Ukrainian 20% English'")
        print("  Example: '50% English 30% Spanish 20% French'")
        language = ask("Language mix")

    # 6. Domain context
    print("\n  What topic area is your dataset about?")
    print("  This helps the LLM generate relevant examples.")
    print("  Examples:")
    print("    'online store, product catalog, customer orders'")
    print("    'medical records, patient symptoms, diagnoses'")
    print("    'software development, code, debugging'")
    print("    'cooking recipes, ingredients, nutrition'")
    domain = ask("Domain / topic area", "")

    # 7. LLM settings
    print("\n--- Generation Settings ---")
    batch_size = ask_int("Examples per API call", BATCH_SIZE, min_val=1, max_val=50)

    print("\n  Temperature controls output variety:")
    print("    0.3-0.5 = consistent, less creative")
    print("    0.7-0.9 = balanced (recommended)")
    print("    1.0-1.3 = very diverse, may produce some invalid entries")
    temperature = ask_float("Temperature", TEMPERATURE, min_val=0.0, max_val=1.5)

    total_examples = ask_int("Target total examples", 500, min_val=10, max_val=100000)

    # 8. Text chunking (advanced, show only if user wants)
    chunk_size = CHUNK_SIZE
    chunk_overlap = CHUNK_OVERLAP
    if ask_yes_no("\nCustomize text chunking? (advanced)", default=False):
        print("  Chunk size = how many characters of raw text per API call.")
        print("  Larger chunks give more context but may be partially ignored.")
        chunk_size = ask_int("Chunk size (characters)", CHUNK_SIZE, min_val=200, max_val=10000)
        chunk_overlap = ask_int("Chunk overlap", CHUNK_OVERLAP, min_val=0, max_val=chunk_size // 2)

    # 9. Prompt
    print("\n--- System Prompt ---")
    print("The system prompt tells the LLM how to generate your dataset.")
    prompt_action = ask_choice(
        "How to create the prompt:",
        ["auto", "manual"],
        default="auto",
        descriptions=[
            "Generate from your answers above (recommended, you can edit later)",
            "Write it yourself now in the console",
        ],
    )

    prompt_file = f"prompts/{project_name}.txt"
    prompt_text = ""

    if prompt_action == "manual":
        print("\nType your prompt (end with an empty line):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        prompt_text = "\n".join(lines)
    else:
        prompt_text = _generate_default_prompt(
            model_description, fmt, extra, language, domain
        )
        print(f"\n  Default prompt will be saved to {prompt_file}")
        print("  You can edit it before running generation.")

    # Save prompt file
    prompt_path = Path(prompt_file)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt_text, encoding="utf-8")
    print(f"  Saved: {prompt_path}")

    # 10. Build config
    config = {
        "project_name": project_name,
        "model_description": model_description,
        "format": fmt,
        "language": language,
        "domain": domain,
        "model": DEFAULT_MODEL,
        "batch_size": batch_size,
        "temperature": temperature,
        "total_examples": total_examples,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "prompt_file": prompt_file,
        "input_dir": "input",
        "output_file": f"output/{project_name}_dataset.json",
    }
    if extra:
        config["extra"] = extra

    # Save config
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIGS_DIR / f"{project_name}.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"\n{'=' * 55}")
    print("  Setup complete! Next steps:")
    print(f"{'=' * 55}")
    print(f"  1. Place .txt files in input/")
    print(f"     This is the raw source material the LLM reads to")
    print(f"     generate training examples. It can be anything:")
    print(f"     documentation, articles, conversations, task lists,")
    print(f"     code snippets — whatever relates to your domain.")
    print(f"     The more diverse the material, the better the dataset.")
    print(f"  2. Review the prompt: {prompt_file}")
    print(f"  3. Set OPENROUTER_API_KEY in .env")
    print(f"  4. Run: python generate.py --config {config_path}")
    print(f"{'=' * 55}")

    return config_path


def _generate_default_prompt(
    model_description: str,
    fmt: str,
    extra: dict,
    language: str,
    domain: str,
) -> str:
    """Generate a sensible default prompt based on wizard answers."""

    from formats import get_format_prompt_hint

    parts = [
        f"You are an expert dataset generator for fine-tuning a language model.",
        f"",
        f"## Task",
        f"The model being trained: {model_description}",
    ]

    if domain:
        parts.append(f"Domain: {domain}")

    parts.extend([
        f"Language: {language}",
        f"",
        f"## Your Job",
        f"Given raw source material, generate high-quality training examples.",
        f"",
    ])

    if fmt == "classification" and "labels" in extra:
        parts.extend([
            f"## Labels",
            f"Classify into: {', '.join(extra['labels'])}",
            f"",
        ])

    parts.extend([
        f"## Rules",
        f"1. Examples must be diverse — vary style, complexity, and phrasing",
        f"2. Examples must be realistic and based on the source material",
        f"3. Do NOT repeat examples",
        f"4. Each example must be self-contained",
        f"5. Match the language distribution: {language}",
        f"",
        f"## Output Format",
        get_format_prompt_hint(fmt),
        f"",
        f"Return ONLY the JSON array, no markdown fences, no explanations.",
    ])

    return "\n".join(parts)
