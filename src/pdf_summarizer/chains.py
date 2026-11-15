"""The map-reduce summarisation chain.

Map    - summarise each chunk independently, in parallel.
Reduce - merge those partial summaries into one validated ``Summary``.

Reducing rather than stuffing the whole document into one prompt keeps the
app working on documents far larger than any context window, and bounds the
cost of a single oversized request.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from pdf_summarizer.chunking import Chunk, ChunkingError, TextChunker
from pdf_summarizer.ingest import PdfDocument
from pdf_summarizer.prompts import (
    MAP_PROMPT,
    REDUCE_FALLBACK_PROMPT,
    REDUCE_PROMPT,
)
from pdf_summarizer.schema import Summary

DEFAULT_MAX_CHUNKS = 60
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_MAP_MAX_WORDS = 150
DEFAULT_TARGET_WORDS = 350


class SummaryError(RuntimeError):
    """Raised when a document cannot be summarised."""


ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class SummaryResult:
    """Everything the UI needs to present a completed summary."""

    summary: Summary
    chunk_summaries: tuple[str, ...]
    model_name: str
    chunk_count: int
    page_count: int
    elapsed_seconds: float

    @property
    def degraded(self) -> bool:
        return self.summary.degraded


# --------------------------------------------------------------------------- #
# Chains
# --------------------------------------------------------------------------- #


def build_map_chain(model: BaseChatModel):
    """Chunk -> short prose summary."""
    return MAP_PROMPT | model | StrOutputParser()


def build_reduce_chain(model: BaseChatModel):
    """Partial summaries -> validated ``Summary``."""
    return REDUCE_PROMPT | model.with_structured_output(Summary)


def build_reduce_fallback_chain(model: BaseChatModel):
    """Partial summaries -> Markdown prose, when structured output is unavailable."""
    return REDUCE_FALLBACK_PROMPT | model | StrOutputParser()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _format_partials(chunk_summaries: Sequence[str], chunks: Sequence[Chunk]) -> str:
    lines: list[str] = []
    for chunk, text in zip(chunks, chunk_summaries, strict=False):
        pages = ", ".join(str(page) for page in chunk.pages)
        lines.append(f"[Chunk {chunk.index + 1} | pages {pages}]\n{text.strip()}")
    return "\n\n".join(lines)


def _model_name(model: BaseChatModel) -> str:
    for attribute in ("model", "model_name"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def summarize_document(
    document: PdfDocument,
    *,
    model: BaseChatModel,
    chunker: TextChunker | None = None,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    map_max_words: int = DEFAULT_MAP_MAX_WORDS,
    target_words: int = DEFAULT_TARGET_WORDS,
    on_progress: ProgressCallback | None = None,
) -> SummaryResult:
    """Summarise `document` with a map-reduce chain.

    Raises:
        SummaryError: for empty documents, chunk budgets that are exceeded, or
            when every map step fails.
    """
    started = time.perf_counter()

    if not document.pages or not document.text.strip():
        raise SummaryError(
            f"{document.name} has no extractable text to summarise."
        )
    if max_concurrency < 1:
        raise SummaryError("max_concurrency must be at least 1.")
    if max_chunks < 1:
        raise SummaryError("max_chunks must be at least 1.")

    chunker = chunker or TextChunker()

    try:
        chunks = chunker.split(document.pages)
    except ChunkingError as exc:
        raise SummaryError(f"Could not split {document.name}: {exc}") from exc

    if len(chunks) > max_chunks:
        raise SummaryError(
            f"{document.name} needs {len(chunks)} chunks but the limit is "
            f"{max_chunks}. Raise MAX_CHUNKS or use larger chunks."
        )

    total = len(chunks)
    if on_progress:
        on_progress(0, total)

    map_chain = build_map_chain(model)
    partials: list[str] = [""] * total
    failures: list[Exception] = []

    with ThreadPoolExecutor(max_workers=min(max_concurrency, total)) as pool:
        futures = {
            pool.submit(
                map_chain.invoke,
                {
                    "document_name": document.name,
                    "chunk_number": chunk.index + 1,
                    "chunk_total": total,
                    "page": ", ".join(str(page) for page in chunk.pages),
                    "chunk_text": chunk.text,
                    "max_words": map_max_words,
                },
            ): chunk.index
            for chunk in chunks
        }

        completed = 0
        for future in as_completed(futures):
            index = futures[future]
            try:
                partials[index] = str(future.result()).strip()
            except Exception as exc:  # noqa: BLE001 - collected, reported below
                failures.append(exc)
                partials[index] = ""
            completed += 1
            if on_progress:
                on_progress(completed, total)

    if failures and all(not partial for partial in partials):
        raise SummaryError(
            f"Every chunk failed to summarise ({len(failures)} errors). "
            f"First error: {failures[0]}"
        )

    usable = [partial for partial in partials if partial]
    if not usable:
        raise SummaryError("The model returned no usable summaries.")

    summary = _reduce(
        document=document,
        model=model,
        chunks=chunks,
        chunk_summaries=usable,
        target_words=target_words,
    )

    if failures:
        summary.limitations.append(
            f"{len(failures)} of {total} chunks could not be summarised "
            "and were omitted."
        )

    return SummaryResult(
        summary=summary,
        chunk_summaries=tuple(usable),
        model_name=_model_name(model),
        chunk_count=total,
        page_count=document.page_count,
        elapsed_seconds=time.perf_counter() - started,
    )


def _reduce(
    *,
    document: PdfDocument,
    model: BaseChatModel,
    chunks: Sequence[Chunk],
    chunk_summaries: Sequence[str],
    target_words: int,
) -> Summary:
    """Merge partial summaries, falling back to prose if structure is unavailable."""
    payload = {
        "document_name": document.name,
        "page_count": document.page_count,
        "chunk_summaries": _format_partials(chunk_summaries, chunks),
        "target_words": target_words,
    }

    try:
        result = build_reduce_chain(model).invoke(payload)
        if isinstance(result, Summary):
            return result
        # Some integrations return a dict; coerce it.
        return Summary.model_validate(result)
    except Exception:  # noqa: BLE001 - structured output is best-effort
        pass

    try:
        prose = build_reduce_fallback_chain(model).invoke(payload)
    except Exception as exc:  # noqa: BLE001
        raise SummaryError(f"The reduce step failed: {exc}") from exc

    return Summary(
        title=document.name,
        executive_summary=str(prose).strip(),
        degraded=True,
        limitations=[
            "The model did not return structured output, so this summary is "
            "free-form text and sections may be missing."
        ],
    )


__all__ = [
    "DEFAULT_MAX_CHUNKS",
    "DEFAULT_MAX_CONCURRENCY",
    "ProgressCallback",
    "SummaryError",
    "SummaryResult",
    "build_map_chain",
    "build_reduce_chain",
    "build_reduce_fallback_chain",
    "summarize_document",
]
