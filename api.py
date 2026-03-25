"""
Dataset Factory — OpenRouter API client.
Sends prompts to DeepSeek (or any model) via OpenRouter and parses JSON responses.
"""

import json
import re
import time
import requests

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    DEFAULT_MODEL,
    MAX_RETRIES,
    RETRY_DELAY,
    TEMPERATURE,
    MAX_TOKENS,
)


def call_llm(
    system_prompt: str,
    user_message: str,
    model: str = DEFAULT_MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> str:
    """Send a prompt to OpenRouter and return the raw text response."""

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY not set. "
            "Copy .env.example to .env and add your key, or set the env variable."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                OPENROUTER_BASE_URL,
                headers=headers,
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else 0
            if status == 429:
                wait = RETRY_DELAY * attempt * 2
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            elif status >= 500:
                print(f"  Server error {status}. Retry {attempt}/{MAX_RETRIES}...")
                time.sleep(RETRY_DELAY * attempt)
            else:
                raise
        except requests.exceptions.ConnectionError:
            print(f"  Connection error. Retry {attempt}/{MAX_RETRIES}...")
            time.sleep(RETRY_DELAY * attempt)

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries")


def _fix_json(text: str) -> str:
    """Try to fix common JSON issues from LLM output."""
    # Remove trailing commas before ] or }
    text = re.sub(r",\s*([}\]])", r"\1", text)
    # Remove single-line comments
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _find_complete_objects(text: str) -> list[dict]:
    """Parse as many complete JSON objects as possible from a truncated array.
    Handles nested braces (chat format with messages arrays).
    """
    results = []
    i = 0
    length = len(text)

    while i < length:
        # Find next object start
        while i < length and text[i] != '{':
            i += 1
        if i >= length:
            break

        # Track brace depth to find matching close
        depth = 0
        start = i
        in_string = False
        escape = False

        while i < length:
            ch = text[i]
            if escape:
                escape = False
            elif ch == '\\' and in_string:
                escape = True
            elif ch == '"' and not escape:
                in_string = not in_string
            elif not in_string:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        # Found complete object
                        obj_str = text[start : i + 1]
                        try:
                            results.append(json.loads(obj_str))
                        except json.JSONDecodeError:
                            try:
                                results.append(json.loads(_fix_json(obj_str)))
                            except json.JSONDecodeError:
                                pass
                        i += 1
                        break
            i += 1
        else:
            # Reached end without closing — truncated object, skip it
            break

    return results


def _extract_json_array(text: str) -> list[dict]:
    """Extract a JSON array from potentially messy LLM output."""
    # Strip markdown fences
    text = text.strip()
    if "```" in text:
        # Remove all markdown fence lines
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Try direct parse first
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Find the array start
    start = text.find("[")
    if start == -1:
        raise ValueError(f"No JSON array found in LLM response:\n{text[:200]}")

    end = text.rfind("]")

    # Try complete array parse
    if end != -1 and end > start:
        fragment = text[start : end + 1]
        for attempt_text in [fragment, _fix_json(fragment)]:
            try:
                return json.loads(attempt_text)
            except json.JSONDecodeError:
                pass

    # Fallback: extract individual objects (handles truncation + nested braces)
    inner = text[start + 1 : end] if (end != -1 and end > start) else text[start + 1 :]
    results = _find_complete_objects(inner)
    if results:
        return results

    raise ValueError(f"Could not parse JSON from LLM response:\n{text[:200]}")


def call_llm_json(
    system_prompt: str,
    user_message: str,
    model: str = DEFAULT_MODEL,
    temperature: float = TEMPERATURE,
    json_retries: int = 2,
) -> list[dict]:
    """Send a prompt and parse the response as a JSON array.
    Retries on JSON parse failures (up to json_retries times).
    """
    last_error = None

    for attempt in range(1 + json_retries):
        try:
            raw = call_llm(system_prompt, user_message, model, temperature)
            result = _extract_json_array(raw)
            if isinstance(result, list) and len(result) > 0:
                return result
        except (ValueError, json.JSONDecodeError) as e:
            last_error = e
            if attempt < json_retries:
                # Slightly lower temperature on retry for more consistent output
                temperature = max(0.3, temperature - 0.2)

    raise ValueError(f"JSON parse failed after {1 + json_retries} attempts: {last_error}")
