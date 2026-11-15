"""Unit tests for credential handling and the model catalogue filter."""

from __future__ import annotations

import pytest

from pdf_summarizer.config import (
    DEFAULT_MODEL,
    ConfigError,
    Settings,
    is_text_generation_model,
    load_settings,
    mask_secret,
)


# --------------------------------------------------------------------------- #
# mask_secret
# --------------------------------------------------------------------------- #


def test_mask_secret_hides_middle_of_key():
    masked = mask_secret("AQ.Ab8dEfGhIjKlMnOpQrStUvWxYz0123456789")

    assert masked.startswith("AQ.")
    assert masked.endswith("6789")
    assert "Ab8dEfGhIjKlMnOpQrStUvWxYz012345" not in masked


@pytest.mark.parametrize("value", [None, "", "   "])
def test_mask_secret_handles_missing_values(value):
    assert mask_secret(value) == "<missing>"


def test_mask_secret_fully_masks_very_short_values():
    assert mask_secret("abc") == "***"
    assert set(mask_secret("abc")) == {"*"}


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_settings_rejects_empty_api_key():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY is empty"):
        Settings(api_key="  ")


def test_settings_defaults_come_from_constants():
    settings = Settings(api_key="x" * 10)

    assert settings.model == DEFAULT_MODEL
    assert settings.max_retries == 3
    assert settings.request_timeout == 120


# --------------------------------------------------------------------------- #
# load_settings
# --------------------------------------------------------------------------- #


@pytest.fixture()
def isolated_env(tmp_path):
    """A .env path that does not exist, so the real project .env is never read."""
    return tmp_path / "absent.env"


def test_load_settings_reads_environment(monkeypatch, isolated_env):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("MAX_RETRIES", "5")

    settings = load_settings(env_path=isolated_env)

    assert settings.api_key == "test-key-value"
    assert settings.model == "gemini-test-model"
    assert settings.max_retries == 5


def test_load_settings_prefers_gemini_key_over_google_key(monkeypatch, isolated_env):
    monkeypatch.setenv("GEMINI_API_KEY", "primary")
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback")

    assert load_settings(env_path=isolated_env).api_key == "primary"


def test_load_settings_falls_back_to_google_key(monkeypatch, isolated_env):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback")

    assert load_settings(env_path=isolated_env).api_key == "fallback"


def test_load_settings_rejects_non_integer_retries(monkeypatch, isolated_env):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")
    monkeypatch.setenv("MAX_RETRIES", "many")

    with pytest.raises(ConfigError, match="MAX_RETRIES must be an integer"):
        load_settings(env_path=isolated_env)


def test_load_settings_reads_dotenv_file_when_present(monkeypatch, tmp_path):
    """A real .env on disk is picked up for keys missing from the environment."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=from-file\n"
        "GEMINI_MODEL=gemini-from-file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    settings = load_settings(env_path=env_file)

    assert settings.api_key == "from-file"
    assert settings.model == "gemini-from-file"


# --------------------------------------------------------------------------- #
# .env fallback parser (used before python-dotenv is installed)
# --------------------------------------------------------------------------- #


def test_fallback_parser_handles_quotes_comments_and_export(tmp_path):
    from pdf_summarizer.config import _read_dotenv_fallback

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "\n"
        "GEMINI_API_KEY=abc123\n"
        'GEMINI_MODEL="gemini-3.1-flash-lite"\n'
        "export MAX_RETRIES='5'\n"
        "REQUEST_TIMEOUT=120  # inline comment\n"
        "MALFORMED_LINE\n",
        encoding="utf-8",
    )

    values = _read_dotenv_fallback(env_file)

    assert values["GEMINI_API_KEY"] == "abc123"
    assert values["GEMINI_MODEL"] == "gemini-3.1-flash-lite"
    assert values["MAX_RETRIES"] == "5"
    assert values["REQUEST_TIMEOUT"] == "120"
    assert "MALFORMED_LINE" not in values


# --------------------------------------------------------------------------- #
# Model catalogue filtering
# --------------------------------------------------------------------------- #


def _model(name: str, methods: list[str] | None = None, output_limit: int = 65536):
    return {
        "name": f"models/{name}",
        "supportedGenerationMethods": methods or ["generateContent", "countTokens"],
        "outputTokenLimit": output_limit,
    }


@pytest.mark.parametrize(
    "name",
    ["gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-flash-latest", "gemma-4-31b-it"],
)
def test_text_models_are_accepted(name):
    assert is_text_generation_model(_model(name)) is True


@pytest.mark.parametrize(
    "name",
    [
        "gemini-2.5-flash-image",
        "gemini-3-pro-image",
        "nano-banana-pro-preview",
        "gemini-2.5-flash-preview-tts",
        "gemini-embedding-001",
        "lyria-3-pro-preview",
        "gemini-robotics-er-2-preview",
        "gemini-2.5-computer-use-preview-10-2025",
        "deep-research-preview-04-2026",
        "antigravity-preview-latest",
    ],
)
def test_non_text_models_are_rejected(name):
    assert is_text_generation_model(_model(name)) is False


def test_model_without_generate_content_is_rejected():
    model = _model("gemini-x", methods=["embedContent"])

    assert is_text_generation_model(model) is False


def test_single_token_output_model_is_rejected():
    model = _model("odd-model", output_limit=1)

    assert is_text_generation_model(model) is False
