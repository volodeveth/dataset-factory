"""
Dataset Factory — Default configuration and constants.
Project-specific settings are defined in YAML config files.
"""

import os
from pathlib import Path

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# === OpenRouter API ===
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-chat-v3-0324"

# === Generation defaults ===
BATCH_SIZE = 10           # examples per API call
MAX_RETRIES = 3           # retries on API failure
RETRY_DELAY = 2           # seconds between retries
REQUEST_DELAY = 0.5       # seconds between API calls (rate limiting)
TEMPERATURE = 0.8         # higher = more variety
MAX_TOKENS = 8192         # max response tokens
PARALLEL_WORKERS = 10     # concurrent API calls

# === Supported output formats ===
SUPPORTED_FORMATS = ["alpaca", "chat", "qa", "classification"]

# === Text chunking ===
CHUNK_SIZE = 1500         # characters per chunk sent to LLM
CHUNK_OVERLAP = 200       # overlap between chunks
