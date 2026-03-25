"""
Dataset Factory — Output format definitions and validation.

Supported formats:
  - alpaca:          instruction / input / output
  - chat:            messages [{role, content}, ...]
  - qa:              question / answer
  - classification:  text / label
"""


# === Format schemas (required fields) ===

SCHEMAS = {
    "alpaca": {
        "required": ["instruction", "input", "output"],
        "description": "Alpaca format — instruction/input/output triplets. "
                       "Used by most LoRA fine-tuning scripts.",
        "example": {
            "instruction": "Summarize the text.",
            "input": "Long text here...",
            "output": "Short summary.",
        },
    },
    "chat": {
        "required": ["messages"],
        "description": "Chat/conversational format — array of {role, content} messages. "
                       "Used for chat model fine-tuning (ChatML, ShareGPT).",
        "example": {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is Python?"},
                {"role": "assistant", "content": "Python is a programming language."},
            ]
        },
    },
    "qa": {
        "required": ["question", "answer"],
        "description": "Question/Answer pairs. "
                       "Simple format for knowledge extraction and QA tasks.",
        "example": {
            "question": "What is the capital of France?",
            "answer": "Paris",
        },
    },
    "classification": {
        "required": ["text", "label"],
        "description": "Text classification format — text with a category label. "
                       "Used for classifiers, routers, sentiment analysis.",
        "example": {
            "text": "Fix the bug in the login form",
            "label": "CODER",
        },
    },
}


def get_format_description(fmt: str) -> str:
    """Return a human-readable description of the format."""
    if fmt not in SCHEMAS:
        raise ValueError(f"Unknown format: {fmt}. Supported: {list(SCHEMAS.keys())}")
    return SCHEMAS[fmt]["description"]


def get_format_example(fmt: str) -> dict:
    """Return an example entry for the given format."""
    return SCHEMAS[fmt]["example"]


def get_format_prompt_hint(fmt: str) -> str:
    """Return a hint for the LLM prompt describing the expected JSON structure."""
    example = SCHEMAS[fmt]["example"]
    import json
    return (
        f"Output format: {fmt}\n"
        f"Each example must be a JSON object with these fields: {SCHEMAS[fmt]['required']}\n"
        f"Example:\n{json.dumps(example, indent=2, ensure_ascii=False)}"
    )


def validate_entry(entry: dict, fmt: str) -> tuple[bool, str]:
    """Validate a single dataset entry against the format schema.
    Returns (is_valid, error_message).
    """
    if not isinstance(entry, dict):
        return False, f"Expected dict, got {type(entry).__name__}"

    required = SCHEMAS[fmt]["required"]
    missing = [f for f in required if f not in entry]
    if missing:
        return False, f"Missing fields: {missing}"

    # Format-specific checks
    if fmt == "chat":
        msgs = entry.get("messages", [])
        if not isinstance(msgs, list) or len(msgs) < 2:
            return False, "Chat format needs at least 2 messages (user + assistant)"
        for msg in msgs:
            if "role" not in msg or "content" not in msg:
                return False, f"Chat message missing role/content: {msg}"

    # Check for empty values
    for field in required:
        val = entry[field]
        if isinstance(val, str) and not val.strip():
            return False, f"Empty value for field: {field}"

    return True, ""


def validate_dataset(dataset: list[dict], fmt: str) -> tuple[list[dict], list[str]]:
    """Validate entire dataset. Returns (valid_entries, errors)."""
    valid = []
    errors = []

    for i, entry in enumerate(dataset):
        ok, err = validate_entry(entry, fmt)
        if ok:
            valid.append(entry)
        else:
            errors.append(f"Entry {i}: {err}")

    return valid, errors


def convert_to_alpaca(entry: dict, fmt: str, instruction: str = "") -> dict:
    """Convert any format entry to Alpaca format for unified export."""
    if fmt == "alpaca":
        return entry

    if fmt == "qa":
        return {
            "instruction": instruction or entry.get("question", ""),
            "input": entry.get("question", ""),
            "output": entry.get("answer", ""),
        }

    if fmt == "classification":
        return {
            "instruction": instruction or "Classify the following text.",
            "input": entry.get("text", ""),
            "output": entry.get("label", ""),
        }

    if fmt == "chat":
        # Extract last user message as input, last assistant as output
        msgs = entry.get("messages", [])
        user_msgs = [m for m in msgs if m["role"] == "user"]
        asst_msgs = [m for m in msgs if m["role"] == "assistant"]
        sys_msgs = [m for m in msgs if m["role"] == "system"]
        return {
            "instruction": sys_msgs[0]["content"] if sys_msgs else instruction,
            "input": user_msgs[-1]["content"] if user_msgs else "",
            "output": asst_msgs[-1]["content"] if asst_msgs else "",
        }

    raise ValueError(f"Cannot convert format: {fmt}")
