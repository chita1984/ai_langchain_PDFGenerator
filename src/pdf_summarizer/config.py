"""Configuration and credential handling.

Everything that needs to know about the Gemini key, the default model, or the
live list of available models goes through this module. It deliberately avoids
importing LangChain at module level so that `scripts/verify_env.py` can use it
before the virtualenv is populated.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

try:  # python-dotenv is a hard dependency, but keep the import defensive
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only hit before deps are installed
    load_dotenv = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
ENV_PATH: Final[Path] = PROJECT_ROOT / ".env"

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_MODEL: Final[str] = "gemini-3.1-flash-lite"
API_BASE: Final[str] = "https://generativelanguage.googleapis.com/v1beta"
GENERATE_METHOD: Final[str] = "generateContent"

# Substrings that identify models we never want in a text-summarisation picker.
_NON_TEXT_MARKERS: Final[tuple[str, ...]] = (
    "embedding",
    "embedcontent",
    "image",
    "nano-banana",
    "tts",
    "transcribe",
    "lyria",
    "robotics",
    "computer-use",
    "deep-research",
    "antigravity",
    "veo",
    "imagen",
)


class ConfigError(RuntimeError):
    """Raised when the environment is not usable."""


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings derived from `.env` / the environment."""

    api_key: str
    model: str = DEFAULT_MODEL
    request_timeout: int = 120
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.api_key or not self.api_key.strip():
            raise ConfigError(
                "GEMINI_API_KEY is empty. Add a key from "
                "https://aistudio.google.com/apikey to your .env file."
            )
        if not self.model or not self.model.strip():
            raise ConfigError("GEMINI_MODEL is empty.")

    @property
    def masked_key(self) -> str:
        return mask_secret(self.api_key)


def mask_secret(secret: str | None, *, keep: int = 4) -> str:
    """Render a secret safe for logs: ``AQ.****wxyz``."""
    if secret is None:
        return "<missing>"
    secret = secret.strip()
    if not secret:
        return "<missing>"
    if len(secret) <= keep:
        return "*" * len(secret)
    return f"{secret[:3]}****{secret[-keep:]}"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc


def _read_dotenv_fallback(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=value`` .env file without python-dotenv.

    Only used before dependencies are installed (e.g. the first run of
    ``scripts/verify_env.py``). Supports comments, blank lines, optional
    ``export`` prefixes and single/double quoted values.
    """
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


def load_settings(*, env_path: Path | None = None) -> Settings:
    """Load `.env` (once) and return validated settings."""
    path = env_path or ENV_PATH
    if path.exists():
        if load_dotenv is not None:
            load_dotenv(dotenv_path=path, override=False)
        else:
            # Dependencies not installed yet - parse manually, never override
            # values that are already present in the real environment.
            for key, value in _read_dotenv_fallback(path).items():
                os.environ.setdefault(key, value)

    # GEMINI_API_KEY is what LangChain's Google GenAI integration reads in v4+;
    # fall back to GOOGLE_API_KEY for users coming from Vertex-style setups.
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    return Settings(
        api_key=(api_key or "").strip(),
        model=(os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip(),
        request_timeout=_int_env("REQUEST_TIMEOUT", 120),
        max_retries=_int_env("MAX_RETRIES", 3),
    )


# --------------------------------------------------------------------------- #
# Live model catalogue (plain REST so it works without the SDK installed)
# --------------------------------------------------------------------------- #


def _http_get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_post_json(
    url: str, payload: dict[str, Any], timeout: int = 60
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def is_text_generation_model(model: dict[str, Any]) -> bool:
    """True when a model entry is a plain text generation model.

    Filters out embeddings, image/TTS/music models and agent previews so the
    UI dropdown only offers models that can actually summarise a document.
    """
    methods = model.get("supportedGenerationMethods") or []
    if GENERATE_METHOD not in methods:
        return False

    name = str(model.get("name", "")).lower()
    if any(marker in name for marker in _NON_TEXT_MARKERS):
        return False

    # Embedding models expose a single-token output limit; exclude defensively.
    if model.get("outputTokenLimit") == 1:
        return False

    return True


def list_models(api_key: str, *, timeout: int = 30) -> list[dict[str, Any]]:
    """Return every model the key can see (both pages of the catalogue)."""
    models: list[dict[str, Any]] = []
    page_token: str | None = None

    while True:
        params = {"key": api_key, "pageSize": "200"}
        if page_token:
            params["pageToken"] = page_token
        url = f"{API_BASE}/models?{urllib.parse.urlencode(params)}"
        payload = _http_get_json(url, timeout=timeout)
        models.extend(payload.get("models", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    return models


@lru_cache(maxsize=8)
def list_text_models(api_key: str, *, _cache_bust: int = 0) -> tuple[str, ...]:
    """Short model names (without the ``models/`` prefix) suitable for chat."""
    names = []
    for model in list_models(api_key):
        if is_text_generation_model(model):
            names.append(str(model["name"]).removeprefix("models/"))
    return tuple(sorted(names))


def generate_text(
    api_key: str,
    model: str,
    prompt: str,
    *,
    max_output_tokens: int = 32,
    timeout: int = 60,
) -> str:
    """Minimal single-turn call used by the Phase 0 smoke test."""
    url = f"{API_BASE}/models/{model}:generateContent?{urllib.parse.urlencode({'key': api_key})}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_output_tokens},
    }
    data = _http_post_json(url, payload, timeout=timeout)

    candidates = data.get("candidates") or []
    if not candidates:
        raise ConfigError(f"No candidates returned by {model}: {data!r}")
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(part.get("text", "") for part in parts).strip()


# --------------------------------------------------------------------------- #
# LangChain chat model factory
# --------------------------------------------------------------------------- #


def get_chat_model(
    *,
    model: str | None = None,
    temperature: float = 0.2,
    max_retries: int | None = None,
    settings: Settings | None = None,
):
    """Return a configured ``ChatGoogleGenerativeAI`` instance.

    Imported lazily so this module stays importable before dependencies land.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = settings or load_settings()
    return ChatGoogleGenerativeAI(
        model=model or settings.model,
        google_api_key=settings.api_key,
        temperature=temperature,
        max_retries=max_retries if max_retries is not None else settings.max_retries,
        timeout=settings.request_timeout,
    )


__all__ = [
    "API_BASE",
    "ConfigError",
    "DEFAULT_MODEL",
    "ENV_PATH",
    "PROJECT_ROOT",
    "Settings",
    "generate_text",
    "get_chat_model",
    "is_text_generation_model",
    "list_models",
    "list_text_models",
    "load_settings",
    "mask_secret",
]
