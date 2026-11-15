"""Tests for retrieval-augmented Q&A, using deterministic fake embeddings."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from pdf_summarizer.chunking import TextChunker
from pdf_summarizer.ingest import PageText, PdfDocument
from pdf_summarizer.rag import DocumentQA, RagError
from pdf_summarizer.schema import Summary


class BagOfWordsEmbeddings(Embeddings):
    """Deterministic embeddings so similarity search is predictable offline."""

    VOCABULARY = (
        "revenue",
        "parcels",
        "drivers",
        "hedging",
        "satisfaction",
        "glasgow",
        "filler",
    )

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(word)) for word in self.VOCABULARY] + [1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class RecordingChatModel(BaseChatModel):
    """Real BaseChatModel that records prompts and returns fixed text.

    Using a genuine model (rather than a stub with a hand-written ``__or__``)
    matters: LCEL builds ``prompt | model`` by calling the prompt's ``__or__``,
    which rejects anything that is not Runnable-like.
    """

    response: str = "Answer based on the excerpts."
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "recording"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.response))]
        )


SMALL_CHUNKER = TextChunker(
    chunk_tokens=40, overlap_tokens=4, counter=lambda text: len(text.split())
)


def make_document(*texts: str) -> PdfDocument:
    return PdfDocument(
        name="ops.pdf",
        pages=tuple(
            PageText(page=index, text=text) for index, text in enumerate(texts, start=1)
        ),
    )


# --------------------------------------------------------------------------- #
# Building the index
# --------------------------------------------------------------------------- #


def test_build_indexes_document():
    document = make_document("revenue increased sharply this year")

    qa = DocumentQA.build(document, embeddings=BagOfWordsEmbeddings())

    assert qa.document_name == "ops.pdf"


def test_empty_document_cannot_be_indexed():
    document = make_document("   ")

    with pytest.raises(RagError, match="no text to index"):
        DocumentQA.build(document, embeddings=BagOfWordsEmbeddings())


def test_retrieval_ranks_the_relevant_page_first():
    document = make_document(
        "filler filler filler filler",
        "parcels and revenue grew strongly",
        "drivers remain hard to hire",
    )
    qa = DocumentQA.build(
        document, embeddings=BagOfWordsEmbeddings(), chunker=SMALL_CHUNKER
    )

    passages = qa.retrieve("revenue", k=1)

    assert "revenue grew" in passages[0].page_content
    assert passages[0].metadata["page"] == 2


def test_retrieved_documents_carry_source_metadata():
    document = make_document("hedging expires in september")
    qa = DocumentQA.build(
        document, embeddings=BagOfWordsEmbeddings(), chunker=SMALL_CHUNKER
    )

    passages = qa.retrieve("hedging", k=1)

    assert passages[0].metadata["source"] == "ops.pdf"
    assert "chunk" in passages[0].metadata


@pytest.mark.parametrize("k", [0, -3])
def test_k_must_be_positive(k):
    document = make_document("some text")
    qa = DocumentQA.build(document, embeddings=BagOfWordsEmbeddings())

    with pytest.raises(RagError, match="k must be at least 1"):
        qa.retrieve("text", k=k)


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected(question):
    document = make_document("some text")
    qa = DocumentQA.build(document, embeddings=BagOfWordsEmbeddings())

    with pytest.raises(RagError, match="non-empty question"):
        qa.retrieve(question)


# --------------------------------------------------------------------------- #
# Asking
# --------------------------------------------------------------------------- #


def test_ask_returns_answer_and_pages():
    document = make_document("revenue rose", "drivers fell")
    qa = DocumentQA.build(
        document, embeddings=BagOfWordsEmbeddings(), chunker=SMALL_CHUNKER
    )

    result = qa.ask("revenue", model=RecordingChatModel(), k=1)

    assert isinstance(result.answer, str)
    assert result.answer
    assert result.pages == (1,)
    assert len(result.passages) == 1


def test_ask_requires_a_model():
    document = make_document("text")
    qa = DocumentQA.build(document, embeddings=BagOfWordsEmbeddings())

    with pytest.raises(RagError, match="chat model is required"):
        qa.ask("text", model=None)


def test_pages_are_deduplicated():
    document = make_document("revenue " * 80)
    qa = DocumentQA.build(
        document, embeddings=BagOfWordsEmbeddings(), chunker=SMALL_CHUNKER
    )

    result = qa.ask("revenue", model=RecordingChatModel(), k=4)

    assert len(result.pages) == len(set(result.pages))
