from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

VOCAB_SIZE = 300
ITEMS_PER_MODEL = 20
MAX_DESCRIPTION_WORDS = 100
MAX_RETRIES = 12
REQUEST_TIMEOUT_S = 180.0

# Creative stages slightly warmer; judgment stages deterministic.
TEMP_VOCAB = 0.2
TEMP_ITEMS = 0.2
TEMP_DESCRIBE = 0.2
TEMP_GUESS = 0.0
TEMP_JUDGE = 0.0
SEED = 42

# Reasoning models (Gemini/etc.) count thinking against max_tokens.
# Keep effort low so the visible JSON answer is not truncated to empty.
REASONING_EFFORT = "low"
MAX_TOKENS_VOCAB = 8192
MAX_TOKENS_ITEMS = 4096
MAX_TOKENS_DESCRIBE = 8192
MAX_TOKENS_GUESS = 1024
MAX_TOKENS_JUDGE = 512


@dataclass(frozen=True)
class ModelSpec:
    key: str
    openrouter_id: str
    display_name: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("grok-4.7", "x-ai/grok-4.7", "Grok 4.7"),
    ModelSpec("claude-opus-5.5", "anthropic/claude-opus-5.5", "Claude Opus 5.5"),
    ModelSpec("gemini-4-neon", "google/gemini-4-neon", "Gemini 4 Neon"),
    ModelSpec("gpt-6.3-astra", "openai/gpt-6.3-astra", "GPT-6.3 Astra"),
)

MODEL_BY_KEY = {m.key: m for m in MODELS}


def require_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return key


def openrouter_headers() -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {require_api_key()}",
        "Content-Type": "application/json",
    }
    referer = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
    title = os.getenv("OPENROUTER_APP_TITLE", "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers
