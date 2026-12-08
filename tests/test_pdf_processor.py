import io

import pytest

from pdf_processor import PDFProcessor
from scripts.sample_pdf import build_sample_pdf


@pytest.fixture(scope="module")
def processor() -> PDFProcessor:
    return PDFProcessor()


@pytest.fixture()
def sample_pdf() -> io.BytesIO:
    return io.BytesIO(
        build_sample_pdf(
            "Hello world. This is a tiny PDF used by the test suite.\n"
            "Revenue grew 18 percent year over year."
        )
    )


def test_extracts_text_from_sample_pdf(processor, sample_pdf):
    text = processor.extract_text_from_pdf(sample_pdf)
    assert "Hello world" in text
    assert "Revenue grew 18 percent" in text


def test_metadata_reports_one_page(processor, sample_pdf):
    metadata = processor.get_pdf_metadata(sample_pdf)
    assert metadata["num_pages"] == 1
    assert metadata["title"] == "Unknown"


def test_clean_text_normalises_whitespace_and_controls(processor):
    raw = "a  b\t c\n\n\n\nd\x00e"
    assert processor.clean_text(raw) == "a b c\n\nde"


def test_count_tokens_is_positive(processor):
    assert processor.count_tokens("hello world") > 0


def test_chunk_text_respects_token_limit(processor):
    text = " ".join(f"This is sentence number {index}." for index in range(120))
    chunks = processor.chunk_text(text, max_tokens=40)
    assert len(chunks) > 1
    assert all(processor.count_tokens(chunk) <= 42 for chunk in chunks)
    assert "sentence number 0" in chunks[0]


def test_chunk_text_hard_splits_oversized_sentence(processor):
    text = "word " * 500
    chunks = processor.chunk_text(text, max_tokens=50)
    assert len(chunks) > 1
    assert all(processor.count_tokens(chunk) <= 52 for chunk in chunks)


def test_chunk_text_rejects_empty_input(processor):
    with pytest.raises(ValueError, match="No extractable text"):
        processor.chunk_text("   \n  ")


def test_chunk_text_rejects_bad_limit(processor):
    with pytest.raises(ValueError, match="greater than zero"):
        processor.chunk_text("some text", max_tokens=0)
