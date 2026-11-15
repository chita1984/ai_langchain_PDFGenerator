"""Tests for token-aware chunking."""

from __future__ import annotations

import pytest

from pdf_summarizer.chunking import (
    Chunk,
    ChunkingError,
    TextChunker,
    merge_adjacent,
    retrieval_chunker,
)
from pdf_summarizer.ingest import PageText


def pages(*texts: str) -> list[PageText]:
    return [PageText(page=i, text=text) for i, text in enumerate(texts, start=1)]


def word_counter(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_tokens": 0},
        {"chunk_tokens": -5},
        {"chunk_tokens": 100, "overlap_tokens": -1},
        {"chunk_tokens": 100, "overlap_tokens": 100},
        {"chunk_tokens": 100, "overlap_tokens": 150},
    ],
)
def test_invalid_budgets_are_rejected(kwargs):
    with pytest.raises(ChunkingError):
        TextChunker(**kwargs)


def test_default_budget_is_positive():
    chunker = TextChunker()

    assert chunker.chunk_tokens > 0
    assert chunker.overlap_tokens < chunker.chunk_tokens


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #


def test_short_page_becomes_single_chunk():
    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=word_counter)

    chunks = chunker.split(pages("a short sentence"))

    assert len(chunks) == 1
    assert chunks[0].text == "a short sentence"
    assert chunks[0].pages == (1,)


def test_chunk_indices_are_sequential_from_zero():
    chunker = TextChunker(chunk_tokens=50, overlap_tokens=5, counter=word_counter)

    chunks = chunker.split(pages(" ".join(["word"] * 100), " ".join(["more"] * 100)))

    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_each_chunk_records_its_page():
    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=word_counter)

    chunks = chunker.split(pages("alpha text", "beta text", "gamma text"))

    assert [chunk.pages for chunk in chunks] == [(1,), (2,), (3,)]


def test_empty_pages_are_skipped():
    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=word_counter)

    chunks = chunker.split(pages("real text here", "   ", ""))

    assert len(chunks) == 1
    assert chunks[0].pages == (1,)


def test_no_usable_text_raises():
    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=word_counter)

    with pytest.raises(ChunkingError, match="no usable text"):
        chunker.split(pages("   ", ""))


def test_no_pages_raises():
    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=word_counter)

    with pytest.raises(ChunkingError, match="No pages"):
        chunker.split([])


def test_long_page_is_split_into_multiple_chunks():
    chunker = TextChunker(chunk_tokens=40, overlap_tokens=4, counter=word_counter)

    chunks = chunker.split(pages(" ".join(["token"] * 200)))

    assert len(chunks) > 1
    assert all(chunk.pages == (1,) for chunk in chunks)


def test_chunk_exceeding_budget_raises():
    """A counter that reports an oversized chunk must be rejected loudly."""

    def greedy_counter(text: str) -> int:
        return 10_000

    chunker = TextChunker(chunk_tokens=100, overlap_tokens=10, counter=greedy_counter)

    with pytest.raises(ChunkingError, match="exceeds the budget"):
        chunker.split(pages("some text"))


def test_custom_counter_is_used():
    seen: list[str] = []

    def recording_counter(text: str) -> int:
        seen.append(text)
        return len(text.split())

    chunker = TextChunker(chunk_tokens=500, overlap_tokens=50, counter=recording_counter)
    chunker.split(pages("count me"))

    assert "count me" in seen


# --------------------------------------------------------------------------- #
# Retrieval chunker
# --------------------------------------------------------------------------- #


def test_retrieval_chunker_stays_below_embedding_limit():
    chunker = retrieval_chunker(counter=word_counter)

    assert chunker.chunk_tokens < 2048


# --------------------------------------------------------------------------- #
# merge_adjacent
# --------------------------------------------------------------------------- #


def make_chunk(index: int, text: str, page: int) -> Chunk:
    return Chunk(index=index, text=text, pages=(page,))


def test_merge_combines_small_chunks():
    chunks = [make_chunk(0, "one two", 1), make_chunk(1, "three four", 2)]

    merged = merge_adjacent(chunks, max_tokens=100, counter=word_counter)

    assert len(merged) == 1
    assert "one two" in merged[0].text
    assert "three four" in merged[0].text


def test_merge_deduplicates_pages_and_keeps_order():
    chunks = [make_chunk(0, "a", 1), make_chunk(1, "b", 1), make_chunk(2, "c", 2)]

    merged = merge_adjacent(chunks, max_tokens=100, counter=word_counter)

    assert merged[0].pages == (1, 2)


def test_merge_respects_token_budget():
    chunks = [make_chunk(i, " ".join(["w"] * 10), i + 1) for i in range(4)]

    merged = merge_adjacent(chunks, max_tokens=12, counter=word_counter)

    assert len(merged) == 4


def test_merge_renumbers_indices():
    chunks = [make_chunk(i, " ".join(["w"] * 10), i + 1) for i in range(4)]

    merged = merge_adjacent(chunks, max_tokens=12, counter=word_counter)

    assert [chunk.index for chunk in merged] == list(range(len(merged)))


def test_merge_of_empty_input_is_empty():
    assert merge_adjacent([], max_tokens=10, counter=word_counter) == []


def test_merge_rejects_non_positive_budget():
    with pytest.raises(ChunkingError):
        merge_adjacent([make_chunk(0, "x", 1)], max_tokens=0, counter=word_counter)
