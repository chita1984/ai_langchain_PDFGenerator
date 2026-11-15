"""Token-aware chunking for summarisation and retrieval.

Two different chunk sizes are needed:

* **Summarisation** wants large chunks (fewer LLM calls, more context each).
* **Retrieval** wants small chunks, and is hard-capped by the embedding model:
  ``gemini-embedding-001`` accepts only 2048 tokens per input.

Token counts come from Gemini itself. OpenAI's tiktoken is deliberately not
used here - it tokenises a different vocabulary and would mis-estimate limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Final, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_summarizer.ingest import PageText

# Gemini's embedding model rejects anything longer than this.
EMBEDDING_TOKEN_LIMIT: Final[int] = 2048

DEFAULT_SUMMARY_CHUNK_TOKENS: Final[int] = 1500
DEFAULT_SUMMARY_OVERLAP_TOKENS: Final[int] = 200
DEFAULT_RETRIEVAL_CHUNK_TOKENS: Final[int] = 400
DEFAULT_RETRIEVAL_OVERLAP_TOKENS: Final[int] = 60

# Rough character-per-token ratio for English prose. Only used as a fallback
# when no real token counter is supplied; Gemini averages ~4 chars/token.
_CHARS_PER_TOKEN: Final[float] = 4.0


@dataclass(frozen=True)
class Chunk:
    """A slice of document text with enough metadata to cite it later."""

    index: int
    text: str
    pages: tuple[int, ...]

    @property
    def chars(self) -> int:
        return len(self.text)

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return f"Chunk({self.index}, pages={self.pages}, chars={self.chars})"


class ChunkingError(RuntimeError):
    """Raised when a document cannot be split into usable chunks."""


TokenCounter = Callable[[str], int]


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


class TextChunker:
    """Split page text into overlapping chunks, preserving page provenance.

    Parameters
    ----------
    counter:
        Callable returning the Gemini token count for a string. Defaults to a
        character-based estimate so the class is usable in tests without
        network access.
    tolerance:
        Fraction of the token budget a chunk may exceed before an error is
        raised. Real tokenisers are not perfectly linear, so a little slack is
        needed.
    """

    def __init__(
        self,
        *,
        chunk_tokens: int = DEFAULT_SUMMARY_CHUNK_TOKENS,
        overlap_tokens: int = DEFAULT_SUMMARY_OVERLAP_TOKENS,
        counter: TokenCounter | None = None,
        tolerance: float = 0.15,
    ) -> None:
        if chunk_tokens <= 0:
            raise ChunkingError("chunk_tokens must be positive.")
        if overlap_tokens < 0:
            raise ChunkingError("overlap_tokens cannot be negative.")
        if overlap_tokens >= chunk_tokens:
            raise ChunkingError(
                f"overlap_tokens ({overlap_tokens}) must be smaller than "
                f"chunk_tokens ({chunk_tokens})."
            )

        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.counter = counter or _approx_tokens
        self.tolerance = tolerance

        # RecursiveCharacterTextSplitter needs character lengths; convert the
        # token budget using the same ratio the counter assumes.
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(chunk_tokens * _CHARS_PER_TOKEN),
            chunk_overlap=int(overlap_tokens * _CHARS_PER_TOKEN),
            length_function=len,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            keep_separator="end",
        )

    # ------------------------------------------------------------------ #

    def split(self, pages: Sequence[PageText]) -> list[Chunk]:
        """Chunk a document, tracking which pages each chunk came from."""
        if not pages:
            raise ChunkingError("No pages to chunk.")

        chunks: list[Chunk] = []
        for page in pages:
            if not page.text.strip():
                continue

            for piece in self._splitter.split_text(page.text):
                cleaned = piece.strip()
                if not cleaned:
                    continue

                tokens = self.counter(cleaned)
                if tokens > self.chunk_tokens * (1 + self.tolerance):
                    raise ChunkingError(
                        f"Chunk of {tokens} tokens exceeds the budget of "
                        f"{self.chunk_tokens} by more than "
                        f"{self.tolerance:.0%}. Reduce chunk_tokens."
                    )

                chunks.append(
                    Chunk(index=len(chunks), text=cleaned, pages=(page.page,))
                )

        if not chunks:
            raise ChunkingError(
                "Document produced no chunks - it may contain no usable text."
            )

        return chunks


def merge_adjacent(chunks: Sequence[Chunk], max_tokens: int, counter: TokenCounter) -> list[Chunk]:
    """Greedily merge neighbouring chunks while under `max_tokens`.

    Small pages produce tiny chunks; merging cuts the number of LLM calls
    without losing page provenance.
    """
    if not chunks:
        return []
    if max_tokens <= 0:
        raise ChunkingError("max_tokens must be positive.")

    merged: list[Chunk] = []
    current: list[Chunk] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        merged.append(
            Chunk(
                index=len(merged),
                text="\n\n".join(chunk.text for chunk in current),
                pages=tuple(dict.fromkeys(page for chunk in current for page in chunk.pages)),
            )
        )
        current = []
        current_tokens = 0

    for chunk in chunks:
        tokens = counter(chunk.text)
        if current and current_tokens + tokens > max_tokens:
            flush()
        current.append(chunk)
        current_tokens += tokens

    flush()
    return merged


def retrieval_chunker(
    *, counter: TokenCounter | None = None
) -> TextChunker:
    """Chunker sized for embedding, safely below the 2048-token hard limit."""
    return TextChunker(
        chunk_tokens=DEFAULT_RETRIEVAL_CHUNK_TOKENS,
        overlap_tokens=DEFAULT_RETRIEVAL_OVERLAP_TOKENS,
        counter=counter,
        tolerance=0.5,
    )


__all__ = [
    "Chunk",
    "ChunkingError",
    "DEFAULT_RETRIEVAL_CHUNK_TOKENS",
    "DEFAULT_SUMMARY_CHUNK_TOKENS",
    "EMBEDDING_TOKEN_LIMIT",
    "TextChunker",
    "retrieval_chunker",
    "merge_adjacent",
]
