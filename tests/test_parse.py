import pytest

from verified_rag.parse import (
    detect_format,
    parse_document,
    parse_html,
    parse_markdown,
)


def kinds_and_texts(blocks):
    result = []
    for block in blocks:
        result.append((block.kind, block.level, block.text))
    return result


def test_markdown_headings_and_paragraphs():
    text = "# Title\n\nFirst para.\n\n## Part\nline a\nline b\n"
    blocks = parse_markdown(text)
    assert kinds_and_texts(blocks) == [
        ("heading", 1, "Title"),
        ("text", 0, "First para."),
        ("heading", 2, "Part"),
        ("text", 0, "line a\nline b"),
    ]


def test_markdown_heading_inside_code_fence_is_text():
    text = "# Real\n\n```\n# not a heading\n\nstill code\n```\n"
    blocks = parse_markdown(text)
    assert len(blocks) == 2
    assert blocks[1].kind == "text"
    assert "# not a heading" in blocks[1].text
    assert "still code" in blocks[1].text


def test_markdown_tilde_fence_and_unclosed_fence():
    text = "~~~\n# inside\n"
    blocks = parse_markdown(text)
    assert len(blocks) == 1
    assert blocks[0].kind == "text"


def test_markdown_closing_hashes_are_removed():
    blocks = parse_markdown("## Setup ##\n\nbody")
    assert blocks[0].text == "Setup"
    assert blocks[0].level == 2


def test_markdown_empty_heading_is_dropped():
    blocks = parse_markdown("# \n\nbody")
    assert len(blocks) == 1
    assert blocks[0].kind == "text"


def test_markdown_hash_without_space_is_text():
    blocks = parse_markdown("#hashtag is not a heading")
    assert blocks[0].kind == "text"


def test_markdown_empty_input():
    assert parse_markdown("") == []
    assert parse_markdown("\n\n  \n") == []


def test_html_headings_and_paragraphs():
    text = "<h1>Title</h1><p>One two.</p><h2>Sub</h2><p>Three.</p>"
    blocks = parse_html(text)
    assert kinds_and_texts(blocks) == [
        ("heading", 1, "Title"),
        ("text", 0, "One two."),
        ("heading", 2, "Sub"),
        ("text", 0, "Three."),
    ]


def test_html_skips_script_style_and_head():
    text = (
        "<html><head><title>Hidden</title></head><body>"
        "<script>var x = 1;</script>"
        "<style>p { color: red }</style>"
        "<p>Shown</p></body></html>"
    )
    blocks = parse_html(text)
    assert kinds_and_texts(blocks) == [("text", 0, "Shown")]


def test_html_inline_tags_do_not_split_words():
    blocks = parse_html("<p>I <b>don</b>'t <a href='x'>know</a></p>")
    assert blocks[0].text == "I don't know"


def test_html_entities_are_decoded():
    blocks = parse_html("<p>fish &amp; chips&nbsp;now</p>")
    assert blocks[0].text == "fish & chips now"


def test_html_list_items_are_separate_blocks():
    blocks = parse_html("<ul><li>one</li><li>two</li></ul>")
    assert kinds_and_texts(blocks) == [
        ("text", 0, "one"),
        ("text", 0, "two"),
    ]


def test_html_break_tag_splits_text():
    blocks = parse_html("<p>line one<br>line two</p>")
    assert len(blocks) == 2


def test_html_break_inside_heading_stays_in_heading():
    blocks = parse_html("<h1>Big<br>Title</h1>")
    assert kinds_and_texts(blocks) == [("heading", 1, "Big Title")]


def test_html_text_without_tags():
    blocks = parse_html("plain text only")
    assert kinds_and_texts(blocks) == [("text", 0, "plain text only")]


def test_html_empty_heading_is_dropped():
    blocks = parse_html("<h2>  </h2><p>body</p>")
    assert kinds_and_texts(blocks) == [("text", 0, "body")]


def test_parse_document_picks_the_parser():
    markdown = parse_document("# A", "markdown")
    html = parse_document("<h1>A</h1>", "html")
    assert markdown[0].text == "A"
    assert html[0].text == "A"


def test_parse_document_rejects_unknown_format():
    with pytest.raises(ValueError):
        parse_document("x", "pdf")


def test_detect_format():
    assert detect_format("a/b/readme.md") == "markdown"
    assert detect_format("notes.MARKDOWN") == "markdown"
    assert detect_format("page.html") == "html"
    assert detect_format("page.HTM") == "html"
    with pytest.raises(ValueError):
        detect_format("data.csv")
