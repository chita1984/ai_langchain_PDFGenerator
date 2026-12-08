"""PDF ingestion: text extraction, cleaning, token counting and chunking."""

import logging
import re
from typing import BinaryIO

import tiktoken
from pypdf import PdfReader

logger = logging.getLogger(__name__)

_METADATA_FIELDS = {
    "title": "/Title",
    "author": "/Author",
    "subject": "/Subject",
}


class PDFProcessor:
    """Turns an uploaded PDF into clean, token-bounded text chunks."""

    def __init__(self) -> None:
        # cl100k_base is a close approximation of Gemini's tokenizer.
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def extract_text_from_pdf(self, pdf_file: BinaryIO) -> str:
        """Return the text of all pages; pages that fail to extract are skipped."""
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            pages = []
            for page_num, page in enumerate(reader.pages, 1):
                try:
                    pages.append(page.extract_text() or "")
                except Exception as exc:  # noqa: BLE001 - one bad page must not kill the run
                    logger.warning("Skipping page %d: %s", page_num, exc)
            return "\n\n".join(pages)
        except Exception as exc:
            raise RuntimeError(f"Error reading PDF: {exc}") from exc

    def clean_text(self, text: str) -> str:
        """Drop control characters and normalise whitespace, keeping paragraphs."""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" ?\n ?", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def count_tokens(self, text: str) -> int:
        """Number of tokens in the text."""
        return len(self.encoding.encode(text, disallowed_special=()))

    def chunk_text(self, text: str, max_tokens: int = 8000) -> list[str]:
        """Split text into chunks of at most max_tokens, breaking on sentences."""
        if not text.strip():
            raise ValueError("No extractable text - the PDF may be scanned images")
        if max_tokens < 1:
            raise ValueError("max_tokens must be greater than zero")

        pieces: list[tuple[str, int]] = []
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
            tokens = self.encoding.encode(sentence, disallowed_special=())
            if len(tokens) > max_tokens:
                # Hard-split a sentence that is longer than a whole chunk.
                for i in range(0, len(tokens), max_tokens):
                    piece_tokens = tokens[i : i + max_tokens]
                    pieces.append((self.encoding.decode(piece_tokens), len(piece_tokens)))
            else:
                pieces.append((sentence, len(tokens)))

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for piece, count in pieces:
            if current and current_tokens + count + 1 > max_tokens:
                chunks.append(" ".join(current))
                current, current_tokens = [], 0
            current.append(piece)
            current_tokens += count + 1  # +1 approximates the joining space
        if current:
            chunks.append(" ".join(current))
        return chunks

    def get_pdf_metadata(self, pdf_file: BinaryIO) -> dict:
        """Return page count plus title/author/subject, or ``{"error": ...}``."""
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            meta = reader.metadata or {}

            def field(key: str):
                return meta.get(key) or "Unknown"

            return {
                "num_pages": len(reader.pages),
                "title": field(_METADATA_FIELDS["title"]),
                "author": field(_METADATA_FIELDS["author"]),
                "subject": field(_METADATA_FIELDS["subject"]),
            }
        except Exception as exc:  # noqa: BLE001 - metadata is best effort
            return {"error": str(exc)}
