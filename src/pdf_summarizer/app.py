"""Streamlit interface for the PDF summariser.

Launch with:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import json

import streamlit as st

from pdf_summarizer.chains import SummaryError, summarize_document
from pdf_summarizer.chunking import TextChunker
from pdf_summarizer.config import (
    ConfigError,
    get_chat_model,
    list_text_models,
    load_settings,
)
from pdf_summarizer.ingest import PdfIngestError, ingest_report, load_pdf

SUMMARY_LENGTHS = {
    "Brief": {"map_max_words": 90, "target_words": 180},
    "Standard": {"map_max_words": 150, "target_words": 350},
    "Detailed": {"map_max_words": 220, "target_words": 600},
}


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=3600, show_spinner=False)
def available_models(api_key: str) -> list[str]:
    """Live model catalogue, cached for an hour."""
    return sorted(list_text_models(api_key))


@st.cache_resource(show_spinner=False)
def qa_index(file_digest: str, _document, api_key: str):  # noqa: ARG001
    """Build the vector index once per document per session."""
    from pdf_summarizer.rag import build_default_qa

    return build_default_qa(_document)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _sidebar(settings) -> tuple[str, str, float]:
    st.sidebar.header("Settings")

    try:
        models = available_models(settings.api_key)
    except Exception as exc:  # noqa: BLE001 - the catalogue is a convenience
        # Never block the app because the model list could not be fetched.
        models = []
        st.sidebar.caption(f"Could not fetch model list ({type(exc).__name__}); "
                           "using the configured model.")

    if not models:
        models = [settings.model]
    default_index = models.index(settings.model) if settings.model in models else 0

    model = st.sidebar.selectbox(
        "Model",
        models,
        index=default_index,
        help="Fetched live from your Gemini account.",
    )
    length = st.sidebar.radio(
        "Summary length",
        list(SUMMARY_LENGTHS),
        index=1,
        horizontal=True,
    )
    temperature = st.sidebar.slider(
        "Temperature", 0.0, 1.0, 0.2, 0.05,
        help="Lower is more faithful to the source.",
    )

    st.sidebar.caption(f"Key: `{settings.masked_key}`")
    return model, length, temperature


def _download_buttons(result) -> None:
    summary = result.summary
    markdown = summary.to_markdown()
    as_json = json.dumps(summary.model_dump(), indent=2)

    left, right = st.columns(2)
    left.download_button(
        "Download Markdown",
        data=markdown,
        file_name=f"{summary.title[:60] or 'summary'}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    right.download_button(
        "Download JSON",
        data=as_json,
        file_name=f"{summary.title[:60] or 'summary'}.json",
        mime="application/json",
        use_container_width=True,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="PDF Summariser", page_icon="📄", layout="wide")

    st.title("📄 PDF Summariser")
    st.caption("LangChain + Gemini · map-reduce summaries and document Q&A")

    try:
        settings = load_settings()
    except ConfigError as exc:
        st.error(f"Configuration problem: {exc}")
        st.stop()

    model_name, length, temperature = _sidebar(settings)
    profile = SUMMARY_LENGTHS[length]

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is None:
        st.info("Upload a PDF to begin. Nothing is written to disk.")
        return

    raw = uploaded.getvalue()

    try:
        document = load_pdf(raw)
    except PdfIngestError as exc:
        st.error(str(exc))
        return

    st.success(ingest_report(document))
    if document.is_probably_scanned:
        st.warning(
            "This PDF appears to be a scan with little extractable text. "
            "Text-based summary quality will be poor."
        )

    summary_tab, qa_tab = st.tabs(["Summary", "Ask questions"])

    # ---------------------------------------------------------------- Summary
    with summary_tab:
        digest = _digest(raw)
        if st.button("Summarise document", type="primary"):
            progress = st.progress(0.0, text="Starting...")
            status = st.empty()

            def on_progress(done: int, total: int) -> None:
                ratio = done / total if total else 0.0
                progress.progress(ratio, text=f"Summarising chunk {done} of {total}")

            try:
                model = get_chat_model(
                    model=model_name, temperature=temperature, settings=settings
                )
                result = summarize_document(
                    document,
                    model=model,
                    chunker=TextChunker(),
                    max_concurrency=4,
                    map_max_words=profile["map_max_words"],
                    target_words=profile["target_words"],
                    on_progress=on_progress,
                )
            except SummaryError as exc:
                progress.empty()
                status.empty()
                st.error(str(exc))
                return

            progress.progress(1.0, text="Done")
            st.session_state[f"summary_{digest}"] = result

        result = st.session_state.get(f"summary_{digest}")
        if result is not None:
            st.caption(
                f"{result.chunk_count} chunks · {result.page_count} pages · "
                f"{result.elapsed_seconds:.1f}s · {result.model_name}"
            )
            if result.degraded:
                st.warning(
                    "The model did not return structured output, so this summary "
                    "is free-form text."
                )
            st.markdown(result.summary.to_markdown())
            _download_buttons(result)

            with st.expander("Partial summaries (map stage)"):
                for index, partial in enumerate(result.chunk_summaries, start=1):
                    st.markdown(f"**Chunk {index}**\n\n{partial}")

    # -------------------------------------------------------------------- Q&A
    with qa_tab:
        st.write(
            "Answers come only from this document. The index lives in memory "
            "for this session."
        )

        if st.button("Build question index"):
            with st.spinner("Embedding document..."):
                try:
                    qa_index(_digest(raw), document, settings.api_key)
                except Exception as exc:  # noqa: BLE001 - surfaced to the user
                    st.error(f"Could not index the document: {exc}")
                    return
            st.success("Index ready.")

        question = st.text_input("Your question", placeholder="What are the main risks?")
        if question:
            index = qa_index(_digest(raw), document, settings.api_key)
            if index is None:
                st.info("Build the question index first.")
                return
            with st.spinner("Thinking..."):
                try:
                    model = get_chat_model(
                        model=model_name, temperature=0.0, settings=settings
                    )
                    answer = index.ask(question, model=model)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Question failed: {exc}")
                    return

            st.markdown(answer.answer)
            if answer.pages:
                st.caption("Pages used: " + ", ".join(f"p. {page}" for page in answer.pages))
            with st.expander("Retrieved passages"):
                for page, passage in zip(answer.pages, answer.passages, strict=False):
                    st.markdown(f"**p. {page}**\n\n> {passage}")


if __name__ == "__main__":
    main()
