from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from verified_rag.chunk import chunk_file
from verified_rag.parse import detect_format
from verified_rag.pdf import clean_cell, parse_pdf, table_to_markdown


def kinds(blocks):
    names = []
    for block in blocks:
        names.append(block.kind)
    return names


def test_detect_format_pdf():
    assert detect_format("report.pdf") == "pdf"
    assert detect_format("REPORT.PDF") == "pdf"


def test_paragraph_becomes_text_block(tmp_path):
    path = make_pdf(tmp_path, [body("Plain words on one page.")])
    blocks = parse_pdf(path)
    assert len(blocks) == 1
    assert blocks[0].kind == "text"
    assert blocks[0].text == "Plain words on one page."
    assert blocks[0].page == 1


def test_wrapped_lines_join_into_one_paragraph(tmp_path):
    words = "word " * 120
    path = make_pdf(tmp_path, [body(words)])
    blocks = parse_pdf(path)
    assert len(blocks) == 1
    assert len(blocks[0].text.split()) == 120


def test_gap_starts_new_paragraph(tmp_path):
    story = [body("First paragraph."), Spacer(1, 30), body("Second one.")]
    path = make_pdf(tmp_path, story)
    blocks = parse_pdf(path)
    assert kinds(blocks) == ["text", "text"]
    assert blocks[1].text == "Second one."


def test_big_font_is_heading(tmp_path):
    story = [big("Main Title", 22), body("Body text follows here.")]
    path = make_pdf(tmp_path, story)
    blocks = parse_pdf(path)
    assert kinds(blocks) == ["heading", "text"]
    assert blocks[0].text == "Main Title"
    assert blocks[0].level == 1


def test_two_sizes_make_two_levels(tmp_path):
    story = [
        big("Top", 24),
        body("Intro paragraph text."),
        big("Sub", 16),
        body("Detail paragraph text."),
    ]
    path = make_pdf(tmp_path, story)
    blocks = parse_pdf(path)
    assert kinds(blocks) == ["heading", "text", "heading", "text"]
    assert blocks[0].level == 1
    assert blocks[2].level == 2


def test_two_line_heading_is_merged(tmp_path):
    title = "A very long title that wraps across two lines of the page"
    story = [big(title, 22), body("Body text follows here. " * 20)]
    path = make_pdf(tmp_path, story, width_scale=0.5)
    blocks = parse_pdf(path)
    assert blocks[0].kind == "heading"
    assert blocks[0].text == title


def test_table_becomes_markdown_block(tmp_path):
    rows = [["Name", "Score"], ["Ann", "90"], ["Bob", "85"]]
    path = make_pdf(tmp_path, [grid(rows)])
    blocks = parse_pdf(path)
    assert kinds(blocks) == ["table"]
    lines = blocks[0].text.split("\n")
    assert lines[0] == "| Name | Score |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| Ann | 90 |"
    assert lines[3] == "| Bob | 85 |"


def test_text_before_and_after_table_keeps_order(tmp_path):
    rows = [["A", "B"], ["1", "2"]]
    story = [body("Before."), Spacer(1, 30), grid(rows)]
    story.append(Spacer(1, 30))
    story.append(body("After."))
    path = make_pdf(tmp_path, story)
    blocks = parse_pdf(path)
    assert kinds(blocks) == ["text", "table", "text"]
    assert blocks[0].text == "Before."
    assert blocks[2].text == "After."


def test_table_cells_are_not_repeated_as_text(tmp_path):
    rows = [["Item", "Cost"], ["Widget", "12"]]
    path = make_pdf(tmp_path, [grid(rows)])
    blocks = parse_pdf(path)
    for block in blocks:
        if block.kind == "text":
            assert "Widget" not in block.text


def test_one_row_grid_stays_text(tmp_path):
    path = make_pdf(tmp_path, [grid([["Only", "Row"]])])
    blocks = parse_pdf(path)
    assert "table" not in kinds(blocks)
    texts = []
    for block in blocks:
        texts.append(block.text)
    assert "Only" in " ".join(texts)


def test_page_numbers_follow_pages(tmp_path):
    story = [body("On page one."), PageBreak(), body("On page two.")]
    path = make_pdf(tmp_path, story)
    blocks = parse_pdf(path)
    assert blocks[0].page == 1
    assert blocks[1].page == 2


def test_blank_pdf_has_no_blocks(tmp_path):
    path = make_pdf(tmp_path, [Spacer(1, 10)])
    assert parse_pdf(path) == []


def test_clean_cell_handles_none_newline_and_pipe():
    assert clean_cell(None) == ""
    assert clean_cell("a\nb") == "a b"
    assert clean_cell("a|b") == "a\\|b"


def test_table_to_markdown_pads_short_rows():
    text = table_to_markdown([["A", "B", "C"], ["1"]])
    assert text.split("\n")[2] == "| 1 |  |  |"


def test_table_to_markdown_skips_blank_rows():
    text = table_to_markdown([["A", "B"], [None, ""], ["1", "2"]])
    assert len(text.split("\n")) == 3


def test_table_to_markdown_needs_two_rows():
    assert table_to_markdown([["A", "B"]]) == ""
    assert table_to_markdown([]) == ""


def test_chunk_file_keeps_table_whole(tmp_path):
    rows = [["Name", "Score"]]
    for i in range(30):
        rows.append(["person" + str(i), str(i)])
    story = [big("Results", 20), body("Scores are below."), grid(rows)]
    path = make_pdf(tmp_path, story)
    chunks = chunk_file(path, max_words=30)
    tables = []
    for chunk in chunks:
        if chunk.is_table:
            tables.append(chunk)
    assert len(tables) == 1
    assert "person29" in tables[0].text
    assert tables[0].heading_path == ("Results",)
    assert tables[0].page_number == 1


def test_chunk_file_records_page_numbers(tmp_path):
    story = [body("On page one."), PageBreak(), body("On page two.")]
    path = make_pdf(tmp_path, story)
    chunks = chunk_file(path)
    pages = []
    for chunk in chunks:
        pages.append(chunk.page_number)
    assert pages == [1, 2]


def body(text):
    style = ParagraphStyle("body", fontName="Helvetica", fontSize=11)
    return Paragraph(text, style)


def big(text, size):
    style = ParagraphStyle(
        "big", fontName="Helvetica-Bold", fontSize=size, leading=size + 4
    )
    return Paragraph(text, style)


def grid(rows):
    table = Table(rows)
    style = TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
    table.setStyle(style)
    return table


def make_pdf(folder, story, width_scale=1.0):
    path = folder / "doc.pdf"
    size = (letter[0] * width_scale, letter[1])
    doc = SimpleDocTemplate(str(path), pagesize=size)
    doc.build(story)
    return path
