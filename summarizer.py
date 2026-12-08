"""LangChain + Gemini calls: map-reduce summaries, analysis and quotes."""

import os
import re

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from prompts import ANALYSIS, CHUNK_SUMMARY, COMBINE, QUOTES, STYLES

load_dotenv()

DEFAULT_MODEL = "gemini-3.1-flash-lite"
MAX_QUOTES = 10


def message_text(message) -> str:
    """Return plain text from a LangChain message, including Gemini 3 block content."""
    text = getattr(message, "text", None)
    if text and not callable(text):
        return str(text)

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", "")))
        return "".join(parts)
    return str(content)


def parse_quotes(response: str) -> list[str]:
    """Turn the quotes prompt response into a clean, de-duplicated list."""
    quotes: list[str] = []
    seen: set[str] = set()
    for line in response.splitlines():
        cleaned = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip(' "“”')
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            quotes.append(cleaned)
    return quotes[:MAX_QUOTES]


class PDFSummarizer:
    """Owns the Gemini client and the four prompt chains."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")

        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.llm = ChatGoogleGenerativeAI(
            model=self.model,
            temperature=0.3,
            google_api_key=key,
            max_retries=2,
        )
        # Gemini 3 content is a list of blocks; message_text joins them safely.
        parser = RunnableLambda(message_text)
        self.chunk_chain = CHUNK_SUMMARY | self.llm | parser
        self.combine_chain = COMBINE | self.llm | parser
        self.analysis_chain = ANALYSIS | self.llm | parser
        self.quotes_chain = QUOTES | self.llm | parser

    def summarize_text(self, text: str, summary_type: str = "detailed") -> str:
        style = STYLES.get(summary_type, STYLES["detailed"])
        return self.chunk_chain.invoke({"style": style, "text": text})

    def summarize_chunks(self, chunks: list[str], summary_type: str = "detailed") -> dict:
        """Summarize every chunk concurrently, then merge the results into one summary."""
        if not chunks:
            raise ValueError("No text chunks to summarize")

        style = STYLES.get(summary_type, STYLES["detailed"])
        inputs = [{"style": style, "text": chunk} for chunk in chunks]
        results = self.chunk_chain.batch(
            inputs, config={"max_concurrency": 4}, return_exceptions=True
        )

        summaries = []
        for index, (chunk, result) in enumerate(zip(chunks, results, strict=True), start=1):
            ok = not isinstance(result, Exception)
            summary = result if ok else f"Error processing chunk: {result}"
            summaries.append(
                {
                    "chunk_number": index,
                    "summary": summary,
                    "ok": ok,
                    "original_length": len(chunk),
                    "summary_length": len(summary) if ok else 0,
                }
            )

        return {
            "individual_summaries": summaries,
            "combined_summary": self.combine_summaries(summaries, summary_type),
            "total_chunks": len(chunks),
            "summary_type": summary_type,
        }

    def combine_summaries(self, chunk_summaries: list[dict], summary_type: str) -> str:
        valid = [item["summary"] for item in chunk_summaries if item.get("ok")]
        if not valid:
            return "No valid summaries were generated."
        if len(valid) == 1:
            return valid[0]

        sections = "\n\n".join(f"Section {i}: {summary}" for i, summary in enumerate(valid, 1))
        style = STYLES.get(summary_type, STYLES["detailed"])
        try:
            return self.combine_chain.invoke({"style": style, "summaries": sections})
        except Exception:  # noqa: BLE001 - keep partial results usable
            return f"Combined Summary:\n\n{sections}"

    def analyze_document_structure(self, text: str) -> dict:
        try:
            analysis = self.analysis_chain.invoke({"text": text[:3000]})
            return {"analysis": analysis, "status": "success"}
        except Exception as exc:  # noqa: BLE001
            return {"analysis": f"Error analyzing document: {exc}", "status": "error"}

    def extract_key_quotes(self, text: str) -> list[str]:
        response = self.quotes_chain.invoke({"text": text[:5000]})
        return parse_quotes(response)
