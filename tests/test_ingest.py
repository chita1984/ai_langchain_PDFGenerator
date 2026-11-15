"""Tests for PDF ingestion and text cleanup."""

from __future__ import annotations

import io

import pytest

from pdf_summarizer.ingest import (
    PdfDocument,
    PdfIngestError,
    clean_text,
    ingest_report,
    load_pdf,
)

# --------------------------------------------------------------------------- #
# clean_text
# --------------------------------------------------------------------------- #


def test_clean_text_collapses_runs_of_blank_lines():
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"


def test_clean_text_strips_null_and_control_bytes():
    assert clean_text("hello\x00 wor\x07ld") == "hello world"


def test_clean_text_normalises_crlf_and_tabs():
    assert clean_text("one\r\ntwo\t\tthree") == "one\ntwo three"


def test_clean_text_strips_leading_and_trailing_whitespace():
    assert clean_text("\n\n  padded  \n\n") == "padded"


def test_clean_text_handles_empty_input():
    assert clean_text("") == ""


# --------------------------------------------------------------------------- #
# load_pdf - happy path
# --------------------------------------------------------------------------- #


def test_extracts_text_from_each_page(pdf_factory):
    path = pdf_factory([["Page one body"], ["Page two body"]])

    document = load_pdf(path)

    assert isinstance(document, PdfDocument)
    assert document.page_count == 2
    assert "Page one body" in document.pages[0].text
    assert "Page two body" in document.pages[1].text


def test_page_numbers_are_one_based(pdf_factory):
    path = pdf_factory([["alpha"], ["beta"], ["gamma"]])

    document = load_pdf(path)

    assert [page.page for page in document.pages] == [1, 2, 3]


def test_document_name_is_the_file_name(pdf_factory):
    path = pdf_factory([["text"]], name="report.pdf")

    assert load_pdf(path).name == "report.pdf"


def test_combined_text_joins_pages_with_blank_line(pdf_factory):
    path = pdf_factory([["first"], ["second"]])

    document = load_pdf(path)

    assert "first" in document.text
    assert "second" in document.text
    assert document.text.index("first") < document.text.index("second")


def test_total_chars_sums_pages(pdf_factory):
    path = pdf_factory([["abc"], ["de"]])

    document = load_pdf(path)

    assert document.total_chars == sum(page.chars for page in document.pages)


def test_loads_from_raw_bytes(pdf_factory):
    path = pdf_factory([["bytes content"]])

    document = load_pdf(path.read_bytes())

    assert "bytes content" in document.text


def test_loads_from_file_like_object(pdf_factory):
    path = pdf_factory([["stream content"]])
    stream = io.BytesIO(path.read_bytes())
    stream.name = "upload.pdf"  # type: ignore[attr-defined]

    document = load_pdf(stream)

    assert "stream content" in document.text


def test_rich_document_is_not_flagged_as_scanned(pdf_factory):
    paragraph = "x" * 300
    path = pdf_factory([[paragraph], [paragraph]])

    document = load_pdf(path)

    assert document.is_probably_scanned is False
    assert document.blank_pages == ()


# --------------------------------------------------------------------------- #
# load_pdf - failure modes
# --------------------------------------------------------------------------- #


def test_empty_bytes_raises():
    with pytest.raises(PdfIngestError, match="empty"):
        load_pdf(b"")


def test_missing_file_raises():
    with pytest.raises(PdfIngestError, match="File not found"):
        load_pdf("C:/definitely/not/here.pdf")


def test_zero_byte_file_raises(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")

    with pytest.raises(PdfIngestError, match="0 bytes"):
        load_pdf(path)


def test_non_pdf_content_raises(tmp_path):
    path = tmp_path / "notpdf.pdf"
    path.write_bytes(b"this is plain text, not a PDF at all")

    with pytest.raises(PdfIngestError, match="not a readable PDF|No extractable text"):
        load_pdf(path)


def test_encrypted_pdf_raises(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("user-password")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(PdfIngestError, match="password protected"):
        load_pdf(path)


def test_text_free_pdf_is_reported_as_scanned(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_blank_page(width=612, height=792)
    path = tmp_path / "scan.pdf"
    with path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(PdfIngestError, match="scanned document"):
        load_pdf(path)


# --------------------------------------------------------------------------- #
# ingest_report
# --------------------------------------------------------------------------- #


def test_report_includes_page_and_char_counts(pdf_factory):
    document = load_pdf(pdf_factory([["abc"], ["def"]]))

    report = ingest_report(document)

    assert "2 pages" in report
    assert "report.pdf" in report or "test.pdf" in report


def test_report_warns_when_little_text(pdf_factory):
    document = load_pdf(pdf_factory([["a"], ["b"]]))

    assert "likely scanned" in ingest_report(document)


def test_short_single_page_memo_is_not_flagged_as_scanned(pdf_factory):
    """A brief but genuine document must not be mistaken for a scan."""
    path = pdf_factory([["Quarterly update: revenue rose 12 percent to 48 million dollars."]])

    document = load_pdf(path)

    assert document.is_probably_scanned is False


def test_many_pages_with_one_title_page_is_flagged_as_scanned(pdf_factory):
    """Density, not absolute length, decides: ten pages have 25 chars total."""
    pages = [["Scanned report title page"]] + [[""] for _ in range(9)]

    document = load_pdf(pdf_factory(pages))

    assert document.is_probably_scanned is True
    assert document.page_count == 10
