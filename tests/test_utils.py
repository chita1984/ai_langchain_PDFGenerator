import pandas as pd

from utils import (
    create_summary_dataframe,
    estimate_processing_time,
    export_summary_to_text,
)


def _summary_data(summary_type: str = "brief") -> dict:
    return {
        "summary_type": summary_type,
        "total_chunks": 2,
        "combined_summary": "The final combined summary.",
        "individual_summaries": [
            {
                "chunk_number": 1,
                "summary": "First chunk summary.",
                "ok": True,
                "original_length": 100,
                "summary_length": 40,
            },
            {
                "chunk_number": 2,
                "summary": "Second chunk failed.",
                "ok": False,
                "original_length": 80,
                "summary_length": 0,
            },
        ],
    }


def test_create_summary_dataframe_has_expected_columns_and_rows():
    frame = create_summary_dataframe(_summary_data())
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == [
        "Chunk",
        "Original Length",
        "Summary Length",
        "Compression Ratio",
        "Status",
    ]
    assert len(frame) == 2
    assert frame.loc[0, "Compression Ratio"] == 0.4
    assert frame.loc[1, "Status"] == "Error"


def test_export_summary_to_text_includes_optional_sections():
    report = export_summary_to_text(
        _summary_data(),
        "report.pdf",
        analysis="Document analysis text.",
        quotes=["First quote"],
    )
    assert "File: report.pdf" in report
    assert "Document analysis text." in report
    assert '1. "First quote"' in report
    assert "The final combined summary." in report
    assert "Chunk 2 (FAILED):" in report


def test_export_summary_to_text_works_without_optionals():
    report = export_summary_to_text(_summary_data())
    assert "DOCUMENT ANALYSIS" not in report
    assert "KEY QUOTES" not in report
    assert "The final combined summary." in report


def test_estimate_processing_time_formats_seconds_and_minutes():
    assert estimate_processing_time(1) == "~5 seconds"
    assert estimate_processing_time(80).startswith("~1 min")
