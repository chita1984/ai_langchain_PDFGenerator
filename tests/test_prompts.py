from prompts import ANALYSIS, CHUNK_SUMMARY, COMBINE, QUOTES, STYLES, SYSTEM


def _rendered(template, **variables) -> str:
    messages = template.invoke(variables).to_messages()
    assert messages[0].content == SYSTEM
    return messages[-1].content


def test_styles_cover_the_ui_options():
    assert set(STYLES) == {"brief", "detailed", "bullet_points", "executive"}


def test_chunk_summary_prompt_includes_style_and_text():
    rendered = _rendered(CHUNK_SUMMARY, style="brief", text="The document body.")
    assert "brief" in rendered
    assert "The document body." in rendered


def test_combine_prompt_includes_sections():
    rendered = _rendered(COMBINE, style="detailed", summaries="Section 1: alpha")
    assert "Section 1: alpha" in rendered
    assert "detailed" in rendered


def test_analysis_prompt_includes_document():
    rendered = _rendered(ANALYSIS, text="Analysis target.")
    assert "Analysis target." in rendered
    assert "Document Type" in rendered


def test_quotes_prompt_includes_document():
    rendered = _rendered(QUOTES, text="Quote target.")
    assert "Quote target." in rendered
    assert "verbatim" in rendered
