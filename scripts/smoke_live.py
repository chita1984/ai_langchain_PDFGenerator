"""Live end-to-end smoke test: real PDF -> real Gemini -> structured summary.

Run manually (not part of the offline test suite):

    .venv\\Scripts\\python.exe scripts\\smoke_live.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from conftest import build_pdf_bytes  # noqa: E402

from pdf_summarizer.chains import summarize_document  # noqa: E402
from pdf_summarizer.config import get_chat_model, load_settings  # noqa: E402
from pdf_summarizer.ingest import ingest_report, load_pdf  # noqa: E402

PAGES = [
    [
        "Northwind Logistics - FY2026 Operations Review",
        "Prepared by the Office of the Chief Operating Officer",
        "",
        "Summary of performance for the financial year ending March 2026.",
        "Total shipments rose 18 percent to 4.2 million parcels, while cost per",
        "parcel fell from 2.31 to 2.04 dollars. The Glasgow depot handled 31",
        "percent of national volume, up from 22 percent a year earlier.",
        "Customer satisfaction improved to 88 percent, driven mainly by a",
        "reduction in next-day delivery failures from 4.1 to 1.9 percent.",
    ],
    [
        "Financial position",
        "Revenue reached 612 million dollars, a 14 percent increase year on",
        "year. Operating margin expanded by 180 basis points to 9.4 percent.",
        "Capital expenditure of 74 million dollars funded two automated sorting",
        "lines and the retrofit of the Leeds facility.",
        "",
        "Risks",
        "Fuel hedging expires in September 2026, exposing roughly 12 percent of",
        "the cost base to spot prices. Driver shortages in the north east",
        "continue, with 140 roles unfilled at year end.",
    ],
    [
        "Priorities for FY2027",
        "1. Commission the third automated sorting line in Glasgow by Q2.",
        "2. Reduce next-day delivery failures below 1.5 percent.",
        "3. Extend fuel hedging to cover 80 percent of forecast consumption.",
        "4. Close the driver vacancy gap through a regional apprenticeship scheme.",
        "",
        "The board approved the operating plan on 14 April 2026 and asked for",
        "quarterly progress reporting against these four priorities.",
    ],
]


def main() -> int:
    settings = load_settings()
    print(f"model: {settings.model} | key: {settings.masked_key}")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fy2026-review.pdf"
        path.write_bytes(build_pdf_bytes(PAGES))
        document = load_pdf(path)

        print(f"ingest: {ingest_report(document)}")

        model = get_chat_model(settings=settings)
        progress: list[str] = []

        result = summarize_document(
            document,
            model=model,
            max_concurrency=3,
            on_progress=lambda done, total: progress.append(f"{done}/{total}"),
        )

    print(f"chunks: {result.chunk_count} | elapsed: {result.elapsed_seconds:.1f}s")
    print(f"progress: {' -> '.join(progress)}")
    print(f"degraded: {result.degraded}")
    print(f"model used: {result.model_name}")
    print("-" * 66)
    print(result.summary.to_markdown())
    print("-" * 66)

    if result.degraded:
        print("WARNING: fell back to free-form prose (structured output failed).")
        return 1
    if not result.summary.key_points:
        print("WARNING: no key points extracted.")
        return 1
    print("LIVE SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
