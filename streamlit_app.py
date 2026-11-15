"""Streamlit entry point.

Run from the repository root:

    .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py

This file exists so `src/` is importable without installing the package.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdf_summarizer.app import main  # noqa: E402

main()
