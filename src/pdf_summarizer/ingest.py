"""PDF ingestion: turn a file into clean, per-page text.

The only job of this module is to get trustworthy text out of a PDF and to be
loud about the cases where it cannot - corrupt files, password protection, and
scanned documents that contain no extractable text at all.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final

from pypdf import PdfReader
from pypdf.errors import PdfReadError

# A page with fewer characters than this is almost certainly an image scan.
_MIN_CHARS_PER_PAGE: Final[int] = 20
# Below this total, treat the whole document as unusable rather than summarising
# something meaningless.
_MIN_TOTAL_CHARS: Final[int] = 200

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACE = re.compile(r"[ \t\u00a0]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")


class PdfIngestError(RuntimeError):
    """Raised when a PDF cannot be turned into usable text."""


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single page (1-based page number)."""

    page: int
    text: str

    @property
    def chars(self) -> int:
        return len(self.text)

    @property
    def is_blank(self) -> bool:
        return self.chars < _MIN_CHARS_PER_PAGE


@dataclass(frozen=True)
class PdfDocument:
    """A fully ingested PDF."""

    name: str
    pages: tuple[PageText, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        """Whole document as one string, pages separated by blank lines."""
        return "\n\n".join(page.text for page in self.pages if page.text)

    @property
    def total_chars(self) -> int:
        return sum(page.chars for page in self.pages)

    @property
    def blank_pages(self) -> tuple[int, ...]:
        return tuple(page.page for page in self.pages if page.is_blank)

    @property
    def is_probably_scanned(self) -> bool:
        """True when there is far too little text for the page count."""
        if self.page_count == 0:
            return True
        if self.total_chars < _MIN_TOTAL_CHARS:
            return True
        return self.total_chars < _MIN_CHARS_PER_PAGE * self.page_count


# --------------------------------------------------------------------------- #
# Text cleanup
# --------------------------------------------------------------------------- #


def clean_text(raw: str) -> str:
    """Normalise whitespace and drop control characters.

    PDF text extraction routinely produces stray control bytes, hard-wrapped
    lines and runs of blank lines. None of that helps a summariser.
    """
    if not raw:
        return ""
    text = _CONTROL_CHARS.sub("", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _EXCESS_NEWLINES.sub("\n\n", text).strip()


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #

Source = str | Path | bytes | IO[bytes]


def _open_source(source: Source) -> tuple[IO[bytes], str]:
    """Return a binary stream plus a display name, without closing callers' files."""
    if isinstance(source, (bytes, bytearray)):
        if not source:
            raise PdfIngestError("The PDF is empty (0 bytes).")
        return io.BytesIO(bytes(source)), "<bytes>"

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise PdfIngestError(f"File not found: {path}")
        if not path.is_file():
            raise PdfIngestError(f"Not a file: {path}")
        if path.stat().st_size == 0:
            raise PdfIngestError(f"The PDF is empty (0 bytes): {path.name}")
        return path.open("rb"), path.name

    # Assume it is already a file-like object (e.g. a Streamlit upload).
    name = getattr(source, "name", "<stream>")
    return source, Path(str(name)).name


def load_pdf(source: Source) -> PdfDocument:
    """Read `source` and return a `PdfDocument`.

    Raises:
        PdfIngestError: for missing, corrupt, encrypted or text-free files.
    """
    stream, name = _open_source(source)
    should_close = isinstance(source, (str, Path))

    try:
        reader = PdfReader(stream)

        if reader.is_encrypted:
            # Many "protected" PDFs are encrypted with an empty owner password
            # and still open fine - try that before giving up.
            try:
                unlocked = reader.decrypt("")
            except Exception:  # noqa: BLE001 - pypdf raises several types
                unlocked = 0
            if not unlocked:
                raise PdfIngestError(
                    f"{name} is password protected. Remove the password and try again."
                )

        pages = tuple(
            PageText(page=index, text=clean_text(page.extract_text() or ""))
            for index, page in enumerate(reader.pages, start=1)
        )

        if not pages:
            raise PdfIngestError(f"{name} contains no pages.")

        document = PdfDocument(
            name=name,
            pages=pages,
            metadata=_read_metadata(reader),
        )

        if document.total_chars == 0:
            raise PdfIngestError(
                f"No extractable text in {name} ({document.page_count} pages). "
                "It is probably a scanned document - OCR is not supported yet."
            )

        return document

    except PdfIngestError:
        raise
    except PdfReadError as exc:
        raise PdfIngestError(f"{name} is not a readable PDF: {exc}") from exc
    except OSError as exc:
        raise PdfIngestError(f"Could not read {name}: {exc}") from exc
    finally:
        if should_close:
            stream.close()


def _read_metadata(reader: PdfReader) -> dict[str, Any]:
    info = reader.metadata
    if info is None:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in info.items():
        name = str(key).lstrip("/")
        if value is not None and str(value).strip():
            cleaned[name] = str(value).strip()
    return cleaned


def ingest_report(document: PdfDocument) -> str:
    """One-line human-readable summary, useful for logs and the UI."""
    parts = [
        f"{document.name}: {document.page_count} pages, {document.total_chars:,} chars"
    ]
    if document.blank_pages:
        shown = ", ".join(str(page) for page in document.blank_pages[:10])
        more = "" if len(document.blank_pages) <= 10 else " ..."
        parts.append(f"blank/near-empty pages: {shown}{more}")
    if document.is_probably_scanned:
        parts.append("WARNING: little or no text - likely scanned")
    return " | ".join(parts)


__all__ = [
    "PageText",
    "PdfDocument",
    "PdfIngestError",
    "Source",
    "clean_text",
    "ingest_report",
    "load_pdf",
]
