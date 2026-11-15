#!/usr/bin/env python
"""Phase 0 gate: verify credentials and toolchain before any real work starts.

Run from anywhere:

    .venv\\Scripts\\python.exe scripts\\verify_env.py

Exit code 0 means the environment is ready. Any FAIL prints a fix hint and the
process exits 1. Secrets are never printed - only a masked form.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdf_summarizer.config import (  # noqa: E402
    ENV_PATH,
    PROJECT_ROOT as CFG_ROOT,
    ConfigError,
    generate_text,
    list_models,
    load_settings,
    mask_secret,
)

# --------------------------------------------------------------------------- #
# Tiny check harness
# --------------------------------------------------------------------------- #

_results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    _results.append((name, ok, detail))
    icon = "PASS" if ok else "FAIL"
    print(f"  [{icon}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def check(name: str):
    """Decorator wrapping a check function that returns (ok, detail)."""

    def wrapper(fn):
        print(f"\n> {name}")
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - report, never crash the gate
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        record(name, bool(ok), detail)
        return fn

    return wrapper


def with_retry(fn, *, attempts: int = 3, base_delay: float = 2.0):
    """Retry transient failures (429 / 5xx) with exponential backoff."""
    last: Exception | None = None
    for index in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            message = str(exc)
            transient = any(
                marker in message for marker in ("429", "500", "502", "503", "504", "timed out")
            )
            if index == attempts - 1 or not transient:
                raise
            delay = base_delay * (2**index)
            print(f"       transient error, retrying in {delay:.0f}s ...")
            time.sleep(delay)
    if last:
        raise last


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


@check("Environment file")
def _check_env_file() -> tuple[bool, str]:
    if not ENV_PATH.exists():
        return False, f"{ENV_PATH} not found - copy .env.example to .env"
    return True, str(ENV_PATH)


@check("Gemini API key present")
def _check_key() -> tuple[bool, str]:
    settings = load_settings()
    return True, f"key={settings.masked_key} model={settings.model}"


@check("Gemini API reachable")
def _check_reachable() -> tuple[bool, str]:
    settings = load_settings()
    models = with_retry(lambda: list_models(settings.api_key))
    return True, f"{len(models)} models visible to this key"


@check("Configured model is usable")
def _check_model() -> tuple[bool, str]:
    settings = load_settings()
    models = with_retry(lambda: list_models(settings.api_key))
    by_name = {str(m.get("name", "")).removeprefix("models/"): m for m in models}

    model = by_name.get(settings.model)
    if model is None:
        available = sorted(
            name
            for name, meta in by_name.items()
            if "generateContent" in (meta.get("supportedGenerationMethods") or [])
        )
        sample = ", ".join(available[:8])
        return False, (
            f"GEMINI_MODEL={settings.model!r} not found. "
            f"Try one of: {sample}"
        )

    methods = model.get("supportedGenerationMethods") or []
    if "generateContent" not in methods:
        return False, f"{settings.model} does not support generateContent ({methods})"

    limit = model.get("inputTokenLimit", "?")
    return True, f"{settings.model} (input limit {limit} tokens)"


@check("Content generation smoke test")
def _check_generate() -> tuple[bool, str]:
    settings = load_settings()
    reply = with_retry(
        lambda: generate_text(
            settings.api_key,
            settings.model,
            "Reply with exactly the word OK and nothing else.",
            max_output_tokens=16,
        )
    )
    if not reply:
        return False, "empty response body"
    return True, f"model replied {reply[:40]!r}"


@check("Python dependencies")
def _check_deps() -> tuple[bool, str]:
    required = {
        "langchain_core": "langchain-core",
        "langchain_google_genai": "langchain-google-genai",
        "langchain_text_splitters": "langchain-text-splitters",
        "pypdf": "pypdf",
        "streamlit": "streamlit",
        "dotenv": "python-dotenv",
    }
    missing: list[str] = []
    versions: list[str] = []
    for module, package in required.items():
        try:
            mod = importlib.import_module(module)
        except ImportError:
            missing.append(package)
            continue
        version = getattr(mod, "__version__", "?")
        versions.append(f"{package}=={version}")

    if missing:
        return False, (
            "missing: " + ", ".join(missing) + ". Fix: "
            ".venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        )
    return True, f"{len(versions)} packages importable"


@check("Git installed")
def _check_git() -> tuple[bool, str]:
    exe = shutil.which("git")
    if not exe:
        return False, "git not on PATH - install Git.Git then reopen the shell"
    version = subprocess.run(
        [exe, "--version"], capture_output=True, text=True, timeout=30
    ).stdout.strip()
    return True, version


@check("GitHub CLI installed")
def _check_gh() -> tuple[bool, str]:
    exe = shutil.which("gh")
    if not exe:
        return False, "gh not on PATH - install GitHub.cli then reopen the shell"
    version = subprocess.run(
        [exe, "--version"], capture_output=True, text=True, timeout=30
    ).stdout.strip().splitlines()[0]
    return True, version


@check("GitHub authenticated")
def _check_gh_auth() -> tuple[bool, str]:
    exe = shutil.which("gh")
    if not exe:
        return False, "skipped - gh missing"
    result = subprocess.run(
        [exe, "auth", "status"], capture_output=True, text=True, timeout=60
    )
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        return False, "not logged in - run: gh auth login --web --git-protocol https"
    account = next(
        (line.strip() for line in output.splitlines() if "account" in line.lower()),
        output.splitlines()[0] if output else "logged in",
    )
    return True, account


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    print("=" * 66)
    print(" Phase 0 environment verification")
    print(f" project : {CFG_ROOT}")
    print(f" python  : {sys.version.split()[0]} ({sys.executable})")
    print("=" * 66)

    failed = [name for name, ok, _ in _results if not ok]
    total = len(_results)

    print("\n" + "=" * 66)
    if failed:
        print(f" RESULT: {total - len(failed)}/{total} checks passed")
        print(" Blocking issues:")
        for name in failed:
            print(f"   - {name}")
        print("=" * 66)
        return 1

    print(f" RESULT: all {total} checks passed - environment is ready.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
