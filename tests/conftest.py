"""Shared test fixtures.

Includes a tiny, fully valid PDF writer so tests can exercise real PDF parsing
without committing binary fixtures to the repository.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf_bytes(pages: list[list[str]]) -> bytes:
    """Build a minimal, spec-valid PDF with Helvetica text on each page.

    Object layout:
        1  catalog
        2  pages tree
        3  font (Helvetica)
        4+ page dictionaries and their content streams, two objects per page
    """
    if not pages:
        raise ValueError("at least one page is required")

    page_object_ids: list[int] = []
    content_streams: dict[int, bytes] = {}
    page_dicts: dict[int, bytes] = {}

    next_id = 4
    for lines in pages:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2

        commands = ["BT", "/F1 12 Tf", "72 720 Td"]
        for index, line in enumerate(lines):
            if index:
                commands.append("0 -16 Td")
            commands.append(f"({_escape_pdf_text(line)}) Tj")
        commands.append("ET")
        content_streams[content_id] = "\n".join(commands).encode("latin-1")

        page_object_ids.append(page_id)
        page_dicts[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("latin-1")

    kids = " ".join(f"{page_id} 0 R" for page_id in page_object_ids)
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {len(page_object_ids)} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        **page_dicts,
    }
    stream_objects = dict(content_streams)

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for object_id in sorted(set(objects) | set(stream_objects)):
        offsets[object_id] = len(out)
        if object_id in stream_objects:
            body = stream_objects[object_id]
            out += f"{object_id} 0 obj\n<< /Length {len(body)} >>\nstream\n".encode()
            out += body
            out += b"\nendstream\nendobj\n"
        else:
            out += f"{object_id} 0 obj\n".encode()
            out += objects[object_id]
            out += b"\nendobj\n"

    xref_offset = len(out)
    count = max(offsets) + 1
    out += f"xref\n0 {count}\n".encode()
    out += b"0000000000 65535 f \n"
    for object_id in range(1, count):
        out += f"{offsets[object_id]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()

    return bytes(out)


@pytest.fixture(autouse=True)
def offline_api_key(monkeypatch):
    """Keep the suite hermetic: never read the developer's real key.

    `load_settings` uses `load_dotenv(override=False)`, so a value already in
    the environment wins over `.env`. Setting a dummy here means tests can
    never accidentally make a billable call or depend on a local `.env`.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "ci-dummy-key-not-real")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


@pytest.fixture()
def pdf_factory(tmp_path: Path) -> Callable[..., Path]:
    """Return a callable ``(pages, name="test.pdf") -> Path`` writing a real PDF."""

    def _factory(pages: list[list[str]], name: str = "test.pdf") -> Path:
        path = tmp_path / name
        path.write_bytes(build_pdf_bytes(pages))
        return path

    return _factory
