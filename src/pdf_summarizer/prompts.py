"""Prompt templates for the map-reduce summariser and retrieval Q&A."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

# --------------------------------------------------------------------------- #
# Map: summarise a single chunk in isolation
# --------------------------------------------------------------------------- #

MAP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You summarise fragments of a longer document. Be faithful to the "
            "text: never invent details, figures or names that are not present.\n"
            "If the fragment is boilerplate (headers, page numbers, references), "
            "say so in one short sentence instead of padding.\n"
            "Reply in at most {max_words} words of plain prose. No preamble.",
        ),
        (
            "human",
            "Document: {document_name}\n"
            "Fragment {chunk_number} of {chunk_total} (page {page}).\n\n"
            "---\n{chunk_text}\n---",
        ),
    ]
)

# --------------------------------------------------------------------------- #
# Reduce: merge fragment summaries into one structured summary
# --------------------------------------------------------------------------- #

REDUCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You merge partial summaries of a single document into one coherent "
            "summary. Use only information present in the partial summaries.\n"
            "Merge duplicates, preserve concrete numbers and names, and order key "
            "points by importance.\n"
            "Target length: about {target_words} words for the executive summary.\n"
            "If the partial summaries contradict each other, note it under "
            "limitations rather than picking a side silently.",
        ),
        (
            "human",
            "Document: {document_name}\n"
            "Pages: {page_count}\n\n"
            "Partial summaries, in document order:\n\n{chunk_summaries}",
        ),
    ]
)

# --------------------------------------------------------------------------- #
# Reduce fallback: same input, prose output (used when structured output fails)
# --------------------------------------------------------------------------- #

REDUCE_FALLBACK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You merge partial summaries of one document into a single readable "
            "summary in Markdown, with an executive summary and a bulleted list "
            "of key points. Use only information present in the inputs.",
        ),
        (
            "human",
            "Document: {document_name}\n\n{chunk_summaries}",
        ),
    ]
)

# --------------------------------------------------------------------------- #
# Q&A over retrieved passages
# --------------------------------------------------------------------------- #

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the provided excerpts from the "
            "document. Cite the page numbers you used, like (p. 4).\n"
            "If the excerpts do not contain the answer, say so plainly - do not "
            "guess, and do not use outside knowledge.",
        ),
        (
            "human",
            "Excerpts:\n\n{context}\n\nQuestion: {question}",
        ),
    ]
)

__all__ = [
    "MAP_PROMPT",
    "QA_PROMPT",
    "REDUCE_FALLBACK_PROMPT",
    "REDUCE_PROMPT",
]
