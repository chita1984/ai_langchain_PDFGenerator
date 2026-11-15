#!/usr/bin/env python
"""Command-line PDF summariser, for batch use and scripting.

Examples:

    python scripts/summarize_cli.py report.pdf
    python scripts/summarize_cli.py report.pdf --length detailed --out summary.md
    python scripts/summarize_cli.py report.pdf --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdf_summarizer.chains import SummaryError, summarize_document  # noqa: E402
from pdf_summarizer.chunking import TextChunker  # noqa: E402
from pdf_summarizer.config import (  # noqa: E402
    ConfigError,
    get_chat_model,
    load_settings,
)
from pdf_summarizer.ingest import PdfIngestError, ingest_report, load_pdf  # noqa: E402

LENGTHS = {
    "brief": (90, 180),
    "standard": (150, 350),
    "detailed": (220, 600),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarise a PDF with Gemini via LangChain.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("pdf", type=Path, help="Path to the PDF to summarise.")
    parser.add_argument("--model", default=None, help="Gemini model; defaults to GEMINI_MODEL.")
    parser.add_argument(
        "--length",
        choices=sorted(LENGTHS),
        default="standard",
        help="How much detail the summary should contain.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write the Markdown summary here.")
    parser.add_argument(
        "--json", action="store_true", help="Print structured JSON instead of Markdown."
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=60,
        help="Abort if the document needs more chunks than this.",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel chunk summaries.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        document = load_pdf(args.pdf)
    except PdfIngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(ingest_report(document), file=sys.stderr)
    if document.is_probably_scanned:
        print(
            "warning: little extractable text - this may be a scanned PDF.",
            file=sys.stderr,
        )

    map_words, target_words = LENGTHS[args.length]
    model_name = args.model or settings.model

    try:
        model = get_chat_model(model=model_name, settings=settings)
        result = summarize_document(
            document,
            model=model,
            chunker=TextChunker(),
            max_concurrency=args.concurrency,
            max_chunks=args.max_chunks,
            map_max_words=map_words,
            target_words=target_words,
            on_progress=lambda done, total: print(f"  chunk {done}/{total}", file=sys.stderr),
        )
    except SummaryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        payload = {
            "summary": result.summary.model_dump(),
            "meta": {
                "model": result.model_name,
                "chunks": result.chunk_count,
                "pages": result.page_count,
                "degraded": result.degraded,
                "elapsed_seconds": round(result.elapsed_seconds, 2),
            },
        }
        output = json.dumps(payload, indent=2)
    else:
        output = result.summary.to_markdown()

    if args.out:
        args.out.write_text(output, encoding="utf-8")
        print(f"written: {args.out}", file=sys.stderr)
    else:
        print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
