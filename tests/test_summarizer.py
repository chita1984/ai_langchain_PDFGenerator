from types import SimpleNamespace

from summarizer import message_text, parse_quotes


def test_message_text_returns_string_content():
    assert message_text(SimpleNamespace(content="hello")) == "hello"


def test_message_text_prefers_text_property():
    assert message_text(SimpleNamespace(text="joined text", content=["ignored"])) == "joined text"


def test_message_text_joins_block_content():
    message = SimpleNamespace(
        content=[
            {"type": "text", "text": "alpha "},
            {"type": "text", "text": "beta"},
        ]
    )
    assert message_text(message) == "alpha beta"


def test_parse_quotes_strips_numbering_and_duplicates():
    response = '1. "First quote"\n- Second quote\n2) First quote\n\n"Third quote"'
    assert parse_quotes(response) == ["First quote", "Second quote", "Third quote"]


def test_parse_quotes_caps_the_list():
    response = "\n".join(f"Quote number {index}" for index in range(25))
    assert len(parse_quotes(response)) == 10
