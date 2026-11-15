"""Tests for the map-reduce summarisation chain.

No network access: a scripted chat model stands in for Gemini.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from pdf_summarizer.chains import (
    SummaryError,
    build_map_chain,
    summarize_document,
)
from pdf_summarizer.chunking import TextChunker
from pdf_summarizer.ingest import PageText, PdfDocument
from pdf_summarizer.schema import Summary


# --------------------------------------------------------------------------- #
# Fake models
# --------------------------------------------------------------------------- #


class ScriptedChatModel(BaseChatModel):
    """Returns canned prose. Does not implement structured output."""

    responses: list[str] = ["a partial summary"]
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        index = min(len(self.seen) - 1, len(self.responses) - 1)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.responses[index]))]
        )


class StructuredChatModel(ScriptedChatModel):
    """Supports structured output, returning a fixed Summary."""

    def with_structured_output(self, schema: Any, **kwargs: Any):
        return RunnableLambda(lambda _: Summary(
            title="Structured title",
            document_type="report",
            executive_summary="Structured executive summary.",
            key_points=["point one", "point two"],
        ))


class FailsOnFirstChunkModel(StructuredChatModel):
    """Raises for the first chunk only, to exercise partial-failure handling."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        joined = " ".join(str(message.content) for message in messages)
        if "Fragment 1 of" in joined:
            raise RuntimeError("simulated provider error")
        return super()._generate(messages, stop, run_manager, **kwargs)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def make_document(*texts: str, name: str = "sample.pdf") -> PdfDocument:
    return PdfDocument(
        name=name,
        pages=tuple(
            PageText(page=index, text=text) for index, text in enumerate(texts, start=1)
        ),
    )


SMALL_CHUNKER = TextChunker(
    chunk_tokens=40, overlap_tokens=4, counter=lambda text: len(text.split())
)


# --------------------------------------------------------------------------- #
# build_map_chain
# --------------------------------------------------------------------------- #


def test_map_chain_returns_plain_text():
    model = ScriptedChatModel(responses=["mapped text"])

    chain = build_map_chain(model)
    result = chain.invoke(
        {
            "document_name": "doc.pdf",
            "chunk_number": 1,
            "chunk_total": 1,
            "page": "1",
            "chunk_text": "some text",
            "max_words": 50,
        }
    )

    assert result == "mapped text"


def test_map_chain_prompt_includes_chunk_text():
    model = ScriptedChatModel()

    build_map_chain(model).invoke(
        {
            "document_name": "doc.pdf",
            "chunk_number": 2,
            "chunk_total": 5,
            "page": "3",
            "chunk_text": "unique-marker-text",
            "max_words": 50,
        }
    )

    joined = " ".join(str(message.content) for message in model.seen[0])
    assert "unique-marker-text" in joined
    assert "Fragment 2 of 5" in joined


# --------------------------------------------------------------------------- #
# summarize_document - happy path
# --------------------------------------------------------------------------- #


def test_structured_summary_is_returned():
    document = make_document(" ".join(["word"] * 200))
    model = StructuredChatModel()

    result = summarize_document(document, model=model, chunker=SMALL_CHUNKER)

    assert result.summary.title == "Structured title"
    assert result.summary.degraded is False
    assert result.chunk_count == len(result.chunk_summaries)


def test_result_records_page_and_chunk_counts():
    document = make_document("alpha " * 80, "beta " * 80)
    model = StructuredChatModel()

    result = summarize_document(document, model=model, chunker=SMALL_CHUNKER)

    assert result.page_count == 2
    assert result.chunk_count >= 2
    assert result.elapsed_seconds >= 0


def test_progress_callback_receives_increments():
    document = make_document(" ".join(["word"] * 200))
    model = StructuredChatModel()
    calls: list[tuple[int, int]] = []

    result = summarize_document(
        document,
        model=model,
        chunker=SMALL_CHUNKER,
        on_progress=lambda done, total: calls.append((done, total)),
    )

    assert calls[0] == (0, result.chunk_count)
    assert calls[-1] == (result.chunk_count, result.chunk_count)
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)


def test_model_name_is_recorded():
    model = ScriptedChatModel()

    result = summarize_document(make_document("text " * 60), model=model, chunker=SMALL_CHUNKER)

    assert result.model_name


# --------------------------------------------------------------------------- #
# summarize_document - degraded path
# --------------------------------------------------------------------------- #


def test_falls_back_to_prose_when_structured_output_unavailable():
    document = make_document(" ".join(["word"] * 120))
    model = ScriptedChatModel(responses=["Free-form merged summary."])

    result = summarize_document(document, model=model, chunker=SMALL_CHUNKER)

    assert result.summary.degraded is True
    assert "Free-form merged summary." in result.summary.executive_summary
    assert result.summary.limitations


def test_degraded_summary_renders_markdown():
    document = make_document(" ".join(["word"] * 120))
    model = ScriptedChatModel(responses=["Free-form summary."])

    result = summarize_document(document, model=model, chunker=SMALL_CHUNKER)
    markdown = result.summary.to_markdown()

    assert "# " in markdown
    assert "Executive summary" in markdown
    assert "Free-form summary." in markdown


# --------------------------------------------------------------------------- #
# summarize_document - failure handling
# --------------------------------------------------------------------------- #


def test_partial_chunk_failure_is_noted_in_limitations():
    document = make_document(" ".join(["word"] * 300))
    model = FailsOnFirstChunkModel(responses=["ok summary"])

    result = summarize_document(
        document, model=model, chunker=SMALL_CHUNKER, max_concurrency=1
    )

    assert any("could not be summarised" in note for note in result.summary.limitations)


def test_empty_document_raises():
    document = make_document("   ")

    with pytest.raises(SummaryError, match="no extractable text"):
        summarize_document(document, model=StructuredChatModel())


def test_document_with_no_pages_raises():
    document = PdfDocument(name="empty.pdf", pages=())

    with pytest.raises(SummaryError, match="no extractable text"):
        summarize_document(document, model=StructuredChatModel())


def test_too_many_chunks_raises():
    document = make_document(" ".join(["word"] * 400))

    with pytest.raises(SummaryError, match="Raise MAX_CHUNKS"):
        summarize_document(
            document, model=StructuredChatModel(), chunker=SMALL_CHUNKER, max_chunks=1
        )


@pytest.mark.parametrize("bad_value", [0, -1])
def test_invalid_max_concurrency_raises(bad_value):
    document = make_document("text " * 60)

    with pytest.raises(SummaryError, match="max_concurrency"):
        summarize_document(
            document, model=StructuredChatModel(), max_concurrency=bad_value
        )


def test_invalid_max_chunks_raises():
    document = make_document("text " * 60)

    with pytest.raises(SummaryError, match="max_chunks"):
        summarize_document(document, model=StructuredChatModel(), max_chunks=0)


def test_all_chunks_failing_raises():
    class AlwaysFailing(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("provider down")

    with pytest.raises(SummaryError, match="Every chunk failed"):
        summarize_document(
            make_document("text " * 80), model=AlwaysFailing(), chunker=SMALL_CHUNKER
        )
