"""Tests for the structured summary contract."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pdf_summarizer.schema import KeyTerm, Summary


def minimal_summary(**overrides) -> Summary:
    payload = {
        "title": "Quarterly Report",
        "executive_summary": "Revenue grew while costs held flat.",
    }
    payload.update(overrides)
    return Summary(**payload)


def test_defaults_are_empty_collections():
    summary = minimal_summary()

    assert summary.key_points == []
    assert summary.key_terms == []
    assert summary.action_items == []
    assert summary.limitations == []
    assert summary.degraded is False
    assert summary.document_type == "unknown"


def test_required_fields_are_enforced():
    with pytest.raises(ValidationError):
        Summary(executive_summary="only one field")


def test_key_terms_are_typed():
    summary = minimal_summary(key_terms=[{"term": "ARR", "definition": "Annual recurring revenue"}])

    assert isinstance(summary.key_terms[0], KeyTerm)
    assert summary.key_terms[0].term == "ARR"


def test_round_trip_through_json():
    original = minimal_summary(
        key_points=["a", "b"],
        key_terms=[KeyTerm(term="KPI", definition="Key performance indicator")],
        action_items=["ship it"],
    )

    restored = Summary.model_validate_json(original.model_dump_json())

    assert restored == original


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #


def test_markdown_includes_title_and_executive_summary():
    markdown = minimal_summary().to_markdown()

    assert markdown.startswith("# Quarterly Report")
    assert "## Executive summary" in markdown
    assert "Revenue grew while costs held flat." in markdown


def test_markdown_omits_empty_sections():
    markdown = minimal_summary().to_markdown()

    assert "## Key points" not in markdown
    assert "## Action items" not in markdown
    assert "## Limitations" not in markdown


def test_markdown_includes_populated_sections():
    markdown = minimal_summary(
        key_points=["point one"],
        key_terms=[KeyTerm(term="ARR", definition="Annual recurring revenue")],
        action_items=["renew contract"],
        limitations=["only three pages were readable"],
    ).to_markdown()

    assert "- point one" in markdown
    assert "**ARR** - Annual recurring revenue" in markdown
    assert "- renew contract" in markdown
    assert "- only three pages were readable" in markdown


def test_markdown_notes_degraded_summaries():
    markdown = minimal_summary(degraded=True).to_markdown()

    assert "without full structured" in markdown


def test_markdown_skips_unknown_document_type():
    assert "Document type" not in minimal_summary().to_markdown()


def test_markdown_includes_known_document_type():
    markdown = minimal_summary(document_type="research paper").to_markdown()

    assert "research paper" in markdown


def test_markdown_ends_with_single_newline():
    markdown = minimal_summary(key_points=["x"]).to_markdown()

    assert markdown.endswith("\n")
    assert not markdown.endswith("\n\n")


def test_markdown_ignores_blank_entries():
    markdown = minimal_summary(key_points=["real", "   "]).to_markdown()

    assert "- real" in markdown
    assert "-   " not in markdown
