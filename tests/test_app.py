"""Smoke tests that execute the Streamlit script in a headless runtime.

`AppTest` runs the real script, so this catches import errors, bad Streamlit
calls and exceptions in the render path that a plain import never would.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture()
def app() -> AppTest:
    instance = AppTest.from_file(str(APP), default_timeout=60)
    instance.run()
    return instance


def test_app_renders_without_exception(app: AppTest):
    assert not app.exception, [str(exc) for exc in app.exception]


def test_app_shows_title(app: AppTest):
    assert app.title[0].value == "📄 PDF Summariser"


def test_app_has_uploader(app: AppTest):
    assert len(app.get("file_uploader")) == 1


def test_app_prompts_for_upload_when_empty(app: AppTest):
    infos = [info.value for info in app.info]
    assert any("Upload a PDF" in message for message in infos)


def test_sidebar_exposes_model_and_length_controls(app: AppTest):
    labels = [widget.label for widget in app.sidebar.selectbox] + [
        widget.label for widget in app.sidebar.radio
    ]
    assert "Model" in labels
    assert "Summary length" in labels


def test_sidebar_masks_the_api_key(app: AppTest):
    captions = [caption.value for caption in app.sidebar.caption]
    joined = " ".join(captions)
    assert "****" in joined, f"expected a masked key, got: {joined}"
