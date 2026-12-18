import pytest

from verified_rag.chunk import (
    Chunk,
    chunk_blocks,
    chunk_document,
    chunk_file,
)
from verified_rag.parse import Block


def make_words(count, prefix="w"):
    words = []
    for i in range(count):
        words.append(prefix + str(i))
    return " ".join(words)


def all_words(chunks):
    words = []
    for chunk in chunks:
        for word in chunk.text.split():
            words.append(word)
    return words


def test_heading_path_follows_nesting():
    text = (
        "# A\n\nintro\n\n## B\n\nbody b\n\n"
        "### C\n\nbody c\n\n## D\n\nbody d\n\n# E\n\nbody e\n"
    )
    chunks = chunk_document(text, "markdown", "doc.md")
    paths = []
    for chunk in chunks:
        paths.append(chunk.heading_path)
    assert paths == [
        ("A",),
        ("A", "B"),
        ("A", "B", "C"),
        ("A", "D"),
        ("E",),
    ]


def test_skipped_heading_level_keeps_path_short():
    text = "# A\n\n#### Deep\n\nbody\n"
    chunks = chunk_document(text, "markdown", "doc.md")
    assert chunks[0].heading_path == ("A", "Deep")


def test_heading_without_body_makes_no_chunk():
    text = "# A\n\n## B\n\nbody\n"
    chunks = chunk_document(text, "markdown", "doc.md")
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("A", "B")


def test_text_before_first_heading_has_empty_path():
    text = "preface\n\n# A\n\nbody\n"
    chunks = chunk_document(text, "markdown", "doc.md")
    assert chunks[0].heading_path == ()
    assert chunks[0].text == "preface"


def test_small_paragraphs_are_packed_together():
    text = "# A\n\none two\n\nthree four\n"
    chunks = chunk_document(text, "markdown", "doc.md", 10)
    assert len(chunks) == 1
    assert chunks[0].text == "one two\n\nthree four"
    assert chunks[0].word_count == 4


def test_paragraphs_split_when_cap_is_reached():
    text = "# A\n\none two\n\nthree four\n\nfive six\n"
    chunks = chunk_document(text, "markdown", "doc.md", 4)
    texts = []
    for chunk in chunks:
        texts.append(chunk.text)
    assert texts == ["one two\n\nthree four", "five six"]


def test_chunk_never_crosses_a_heading():
    text = "# A\n\none\n\n# B\n\ntwo\n"
    chunks = chunk_document(text, "markdown", "doc.md", 100)
    assert len(chunks) == 2


def test_long_paragraph_splits_at_sentences():
    sentence = make_words(9) + "."
    text = "# A\n\n" + " ".join([sentence] * 5) + "\n"
    chunks = chunk_document(text, "markdown", "doc.md", 20)
    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.word_count <= 20
        assert chunk.text.endswith(".")


def test_long_sentence_splits_by_word_windows():
    text = "# A\n\n" + make_words(25) + "\n"
    chunks = chunk_document(text, "markdown", "doc.md", 10)
    sizes = []
    for chunk in chunks:
        sizes.append(chunk.word_count)
    assert sizes == [10, 10, 5]


def test_long_code_block_keeps_its_lines():
    lines = []
    for i in range(6):
        lines.append("call_" + str(i) + "(a, b)")
    code = "```\n" + "\n".join(lines) + "\n```"
    chunks = chunk_document("# A\n\n" + code, "markdown", "d.md", 8)
    assert len(chunks) > 1
    joined = "\n".join(chunk_texts(chunks))
    for line in lines:
        assert line in joined
    assert "\n" in chunks[0].text


def chunk_texts(chunks):
    texts = []
    for chunk in chunks:
        texts.append(chunk.text)
    return texts


def test_oversized_paragraph_is_flushed_in_order():
    big = make_words(30) + "."
    text = "# A\n\nsmall one\n\n" + big + "\n\nsmall two\n"
    chunks = chunk_document(text, "markdown", "doc.md", 12)
    texts = chunk_texts(chunks)
    assert texts[0] == "small one"
    assert texts[-1] == "small two"


def test_no_words_are_lost_or_reordered():
    parts = []
    for i in range(12):
        parts.append("# H" + str(i) + "\n\n" + make_words(37, "p"))
    text = "\n\n".join(parts)
    for cap in [1, 5, 13, 50, 300]:
        chunks = chunk_document(text, "markdown", "d.md", cap)
        expected = []
        for _ in range(12):
            for word in make_words(37, "p").split():
                expected.append(word)
        assert all_words(chunks) == expected
        for chunk in chunks:
            assert chunk.word_count <= cap


def test_positions_and_source_are_set():
    text = "# A\n\none\n\n# B\n\ntwo\n"
    chunks = chunk_document(text, "markdown", "guide.md", 100)
    assert [chunk.position for chunk in chunks] == [0, 1]
    assert chunks[0].source == "guide.md"
    assert chunks[1].source == "guide.md"


def test_with_path_prefixes_the_headings():
    chunk = Chunk("s", 0, ("A", "B"), "body", 1)
    assert chunk.with_path() == "A > B\n\nbody"
    bare = Chunk("s", 0, (), "body", 1)
    assert bare.with_path() == "body"


def test_html_document_end_to_end():
    text = (
        "<h1>Guide</h1><p>Intro text.</p>"
        "<h2>Install</h2><ul><li>step one</li><li>step two</li></ul>"
    )
    chunks = chunk_document(text, "html", "guide.html", 100)
    assert len(chunks) == 2
    assert chunks[1].heading_path == ("Guide", "Install")
    assert chunks[1].text == "step one\n\nstep two"


def test_max_words_must_be_positive():
    blocks = [Block("text", 0, "hello")]
    with pytest.raises(ValueError):
        chunk_blocks(blocks, "s", 0)


def test_empty_document_has_no_chunks():
    assert chunk_document("", "markdown", "e.md") == []
    assert chunk_document("", "html", "e.html") == []


def test_default_cap_is_300_words():
    text = "# A\n\n" + make_words(650) + "\n"
    chunks = chunk_document(text, "markdown", "doc.md")
    sizes = []
    for chunk in chunks:
        sizes.append(chunk.word_count)
    assert sizes == [300, 300, 50]


def test_chunk_file_reads_and_detects_format(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("# T\n\nhello world\n", encoding="utf-8")
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0].source == str(path)
    assert chunks[0].text == "hello world"


def test_chunk_file_rejects_unknown_suffix(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        chunk_file(path)


def test_table_block_is_its_own_chunk():
    table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    blocks = [
        Block("text", 0, "Before.", 1),
        Block("table", 0, table, 1),
        Block("text", 0, "After.", 1),
    ]
    chunks = chunk_blocks(blocks, "s")
    assert len(chunks) == 3
    assert chunks[1].is_table is True
    assert chunks[1].text == table
    assert chunks[0].is_table is False
    assert chunks[2].is_table is False


def test_table_bigger_than_limit_is_never_split():
    rows = ["| a | b |", "| --- | --- |"]
    for _ in range(50):
        rows.append("| x | y |")
    table = "\n".join(rows)
    chunks = chunk_blocks([Block("table", 0, table, 2)], "s", 10)
    assert len(chunks) == 1
    assert chunks[0].text == table
    assert chunks[0].word_count > 10
    assert chunks[0].page_number == 2


def test_table_uses_current_heading_path():
    blocks = [
        Block("heading", 1, "Results", 1),
        Block("table", 0, "| A |\n| --- |\n| 1 |", 1),
    ]
    chunks = chunk_blocks(blocks, "s")
    assert chunks[0].heading_path == ("Results",)
    assert chunks[0].with_path().startswith("Results\n\n| A |")


def test_text_chunks_split_when_page_changes():
    blocks = [
        Block("text", 0, "Page one text.", 1),
        Block("text", 0, "Page two text.", 2),
    ]
    chunks = chunk_blocks(blocks, "s")
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2


def test_same_page_text_stays_together():
    blocks = [
        Block("text", 0, "First.", 3),
        Block("text", 0, "Second.", 3),
    ]
    chunks = chunk_blocks(blocks, "s")
    assert len(chunks) == 1
    assert chunks[0].page_number == 3


def test_markdown_chunks_have_no_page_and_no_table():
    chunks = chunk_document("# T\n\nBody text.", "markdown", "s")
    assert chunks[0].page_number == 0
    assert chunks[0].is_table is False
