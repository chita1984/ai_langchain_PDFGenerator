"""Phase 0 gate: prove the API key, model and GitHub login work.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\verify_env.py
    .\\.venv\\Scripts\\python.exe scripts\\verify_env.py --skip-github
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
REQUIRED_PACKAGES = [
    "streamlit",
    "langchain_core",
    "langchain_google_genai",
    "pypdf",
    "dotenv",
    "pandas",
    "tiktoken",
]


def masked(key: str) -> str:
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}...{key[-4:]}"


def api_request(path: str, key: str, body: dict | None = None) -> dict:
    url = f"{API_BASE}/{path}?key={key}"
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode())


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the local toolchain and credentials.")
    parser.add_argument("--skip-github", action="store_true", help="Do not check gh auth")
    args = parser.parse_args()

    failures: list[str] = []

    def check(ok: bool, label: str, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {label}{f'  ({detail})' if detail else ''}")
        if not ok:
            failures.append(label)

    print("PDF AI Summarizer - environment check")
    print("=" * 42)

    env_file = ROOT / ".env"
    check(env_file.exists(), ".env exists", str(env_file))

    key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    check(bool(key), "GEMINI_API_KEY is set", masked(key) if key else "missing")
    check(len(key) >= 20, "GEMINI_API_KEY looks complete", f"{len(key)} chars")
    print(f"      model: {model}")

    for package in REQUIRED_PACKAGES:
        try:
            importlib.import_module(package)
            check(True, f"import {package}")
        except Exception as exc:  # noqa: BLE001
            check(False, f"import {package}", str(exc))

    if key:
        try:
            info = api_request(f"models/{model}", key)
            methods = info.get("supportedGenerationMethods", [])
            check("generateContent" in methods, "model supports generateContent", info.get("displayName", model))
        except Exception as exc:  # noqa: BLE001
            check(False, "model lookup", str(exc))

        body = {"contents": [{"parts": [{"text": "Reply with exactly: OK"}]}]}
        last_error = ""
        for attempt in range(1, 4):
            try:
                result = api_request(f"models/{model}:generateContent", key, body)
                parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(part.get("text", "") for part in parts).strip()
                check(text.upper() == "OK", "live generateContent call", repr(text))
                last_error = ""
                break
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                if exc.code in (429, 503) and attempt < 3:
                    time.sleep(2 * attempt)
                    continue
                break
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                break
        if last_error:
            check(False, "live generateContent call", last_error)

    check(shutil.which("git") is not None, "git is installed")
    if not args.skip_github:
        gh = shutil.which("gh")
        check(gh is not None, "gh is installed")
        if gh:
            completed = subprocess.run([gh, "auth", "status"], capture_output=True, text=True)
            detail = "" if completed.returncode == 0 else "run: gh auth login"
            check(completed.returncode == 0, "gh is authenticated", detail)

    print("=" * 42)
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
