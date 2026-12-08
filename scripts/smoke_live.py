"""Live end-to-end smoke test: build a PDF, extract it, and summarize it with Gemini.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_live.py
    .\\.venv\\Scripts\\python.exe scripts\\smoke_live.py --model gemini-3.5-flash-lite
"""

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdf_processor import PDFProcessor  # noqa: E402
from scripts.sample_pdf import build_sample_pdf  # noqa: E402
from summarizer import PDFSummarizer  # noqa: E402

SAMPLE_TEXT = (
    "Quarterly Operations Review\n"
    "Revenue grew 18 percent year over year, driven by strong demand in the enterprise segment.\n"
    "Customer retention improved to 94 percent after the support team reduced first-response time.\n"
    "Supply chain costs increased by 6 percent because of higher freight rates.\n"
    "The leadership team recommends investing in automation to protect margins next year.\n"
    "Risks include currency volatility and a planned manufacturing expansion in a new region.\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full pipeline once against Gemini.")
    parser.add_argument("--model", default=None, help="Override GEMINI_MODEL for this run")
    args = parser.parse_args()

    processor = PDFProcessor()
    summarizer = PDFSummarizer(args.model)

    print(f"Model: {summarizer.model}")
    pdf_bytes = build_sample_pdf(SAMPLE_TEXT)
    print(f"Sample PDF: {len(pdf_bytes)} bytes")

    raw_text = processor.extract_text_from_pdf(io.BytesIO(pdf_bytes))
    clean_text = processor.clean_text(raw_text)
    print(f"Extracted: {len(raw_text)} chars -> cleaned: {len(clean_text)} chars")
    if "Revenue grew 18 percent" not in clean_text:
        print("FAIL: sample text was not extracted from the PDF")
        return 1

    chunks = processor.chunk_text(clean_text, max_tokens=30)
    print(f"Chunks: {len(chunks)}")
    if len(chunks) < 2:
        print("FAIL: expected the sample to produce more than one chunk")
        return 1

    summary_data = summarizer.summarize_chunks(chunks, "brief")
    print(f"Combined summary ({summary_data['summary_type']}):")
    print(summary_data["combined_summary"])

    analysis = summarizer.analyze_document_structure(clean_text)
    print(f"\nAnalysis status: {analysis['status']}")

    quotes = summarizer.extract_key_quotes(clean_text)
    print(f"Quotes found: {len(quotes)}")

    if not summary_data["combined_summary"].strip():
        print("FAIL: Gemini returned an empty summary")
        return 1
    if analysis["status"] != "success":
        print("FAIL: document analysis failed")
        return 1
    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
