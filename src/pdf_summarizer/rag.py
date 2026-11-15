"""Retrieval-augmented Q&A over a single ingested PDF.

The document is chunked small enough for the embedding model's 2048-token
hard limit and stored in memory. Nothing is persisted, so each session starts
clean and no user document is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore

from pdf_summarizer.chunking import TextChunker, retrieval_chunker
from pdf_summarizer.ingest import PdfDocument
from pdf_summarizer.prompts import QA_PROMPT

DEFAULT_RETRIEVED_PASSAGES = 4


class RagError(RuntimeError):
    """Raised when a document cannot be indexed or queried."""


@dataclass(frozen=True)
class QAResult:
    """An answer plus the pages it was drawn from."""

    answer: str
    pages: tuple[int, ...]
    passages: tuple[str, ...]


def _to_documents(document: PdfDocument, chunker: TextChunker) -> list[Document]:
    chunks = chunker.split(document.pages)
    return [
        Document(
            page_content=chunk.text,
            metadata={
                "page": chunk.pages[0] if chunk.pages else 0,
                "chunk": chunk.index,
                "source": document.name,
            },
        )
        for chunk in chunks
    ]


class DocumentQA:
    """A question-answering index over one PDF."""

    def __init__(
        self,
        store: InMemoryVectorStore,
        document: PdfDocument,
    ) -> None:
        self._store = store
        self._document = document

    @classmethod
    def build(
        cls,
        document: PdfDocument,
        *,
        embeddings: Embeddings,
        chunker: TextChunker | None = None,
    ) -> "DocumentQA":
        if not document.text.strip():
            raise RagError(f"{document.name} contains no text to index.")

        documents = _to_documents(document, chunker or retrieval_chunker())
        if not documents:
            raise RagError(f"{document.name} produced no indexable chunks.")

        store = InMemoryVectorStore(embedding=embeddings)
        store.add_documents(documents)
        return cls(store, document)

    # ------------------------------------------------------------------ #

    @property
    def document_name(self) -> str:
        return self._document.name

    def retrieve(self, question: str, *, k: int = DEFAULT_RETRIEVED_PASSAGES) -> list[Document]:
        """Return the passages most similar to `question`."""
        if not question.strip():
            raise RagError("Ask a non-empty question.")
        if k < 1:
            raise RagError("k must be at least 1.")
        return self._store.similarity_search(question, k=k)

    def ask(
        self,
        question: str,
        *,
        model,
        k: int = DEFAULT_RETRIEVED_PASSAGES,
    ) -> QAResult:
        """Answer `question` using only the retrieved passages."""
        if model is None:
            raise RagError("A chat model is required.")

        passages = self.retrieve(question, k=k)
        if not passages:
            return QAResult(
                answer="No relevant passages were found in the document.",
                pages=(),
                passages=(),
            )

        context = "\n\n".join(
            f"[p. {doc.metadata.get('page', '?')}] {doc.page_content}" for doc in passages
        )

        chain = QA_PROMPT | model | StrOutputParser()
        try:
            answer = chain.invoke({"context": context, "question": question})
        except Exception as exc:  # noqa: BLE001
            raise RagError(f"Question answering failed: {exc}") from exc

        pages = tuple(
            dict.fromkeys(
                int(doc.metadata["page"])
                for doc in passages
                if doc.metadata.get("page") is not None
            )
        )
        return QAResult(
            answer=str(answer).strip(),
            pages=pages,
            passages=tuple(doc.page_content for doc in passages),
        )


def build_default_qa(document: PdfDocument) -> DocumentQA:
    """Build a `DocumentQA` using Gemini embeddings from the environment."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    from pdf_summarizer.config import load_settings

    settings = load_settings()
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=settings.api_key,
        max_retries=settings.max_retries,
    )
    return DocumentQA.build(document, embeddings=embeddings)


__all__ = ["DocumentQA", "QAResult", "RagError", "build_default_qa"]
