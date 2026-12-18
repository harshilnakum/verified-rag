import os

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from fakes import FakeModel
from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder
from verified_rag.ingest import IngestError, ingest_file

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)

MARKDOWN = b"# Guide\n\nFirst paragraph.\n\n## Setup\n\nSecond paragraph."
HTML = b"<h1>Page</h1><p>Hello there.</p><script>x()</script>"


@pytest.fixture
def conn():
    connection = connect(DATABASE_URL)
    connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
    connection.execute("DROP TABLE IF EXISTS documents CASCADE")
    apply_schema(connection)
    yield connection
    connection.close()


@pytest.fixture
def embedder():
    return Embedder(FakeModel())


def count_rows(conn, table):
    return conn.execute("SELECT count(*) FROM " + table).fetchone()[0]


def pdf_bytes(tmp_path):
    path = tmp_path / "doc.pdf"
    style = ParagraphStyle("body", fontName="Helvetica", fontSize=11)
    table = Table([["Name", "Score"], ["Ann", "90"]])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    story = [Paragraph("Scores are listed below.", style), Spacer(1, 30), table]
    SimpleDocTemplate(str(path), pagesize=letter).build(story)
    return path.read_bytes()


def test_markdown_is_chunked_and_stored(conn, embedder):
    result = ingest_file(conn, embedder, "t1", "guide.md", MARKDOWN)
    assert result.duplicate is False
    assert result.chunks == 2
    assert result.tables == 0
    assert count_rows(conn, "documents") == 1
    assert count_rows(conn, "chunks") == 2


def test_chunks_are_embedded_with_their_heading_path(conn, embedder):
    model = embedder.get_model()
    ingest_file(conn, embedder, "t1", "guide.md", MARKDOWN)
    assert model.calls == [
        ["Guide\n\nFirst paragraph.", "Guide > Setup\n\nSecond paragraph."]
    ]


def test_html_scripts_are_skipped(conn, embedder):
    result = ingest_file(conn, embedder, "t1", "page.html", HTML)
    assert result.chunks == 1
    row = conn.execute("SELECT content FROM chunks").fetchone()
    assert row[0] == "Hello there."


def test_pdf_is_stored_with_table_and_pages(conn, embedder, tmp_path):
    data = pdf_bytes(tmp_path)
    result = ingest_file(conn, embedder, "t1", "doc.pdf", data)
    assert result.tables == 1
    rows = conn.execute(
        "SELECT is_table, page_number FROM chunks ORDER BY is_table"
    ).fetchall()
    assert rows == [(False, 1), (True, 1)]
    row = conn.execute("SELECT source_type FROM documents").fetchone()
    assert row[0] == "pdf"


def test_same_file_again_is_a_duplicate_and_not_embedded(conn, embedder):
    first = ingest_file(conn, embedder, "t1", "guide.md", MARKDOWN)
    model = embedder.get_model()
    calls = len(model.calls)
    second = ingest_file(conn, embedder, "t1", "other.md", MARKDOWN)
    assert second.duplicate is True
    assert second.doc_id == first.doc_id
    assert len(model.calls) == calls
    assert count_rows(conn, "documents") == 1


def test_same_file_in_another_tenant_is_new(conn, embedder):
    ingest_file(conn, embedder, "t1", "guide.md", MARKDOWN)
    result = ingest_file(conn, embedder, "t2", "guide.md", MARKDOWN)
    assert result.duplicate is False
    assert count_rows(conn, "documents") == 2


def test_file_with_no_text_is_rejected(conn, embedder):
    with pytest.raises(IngestError):
        ingest_file(conn, embedder, "t1", "empty.md", b"\n\n   \n")
    assert count_rows(conn, "documents") == 0


def test_bad_utf8_is_rejected(conn, embedder):
    with pytest.raises(IngestError):
        ingest_file(conn, embedder, "t1", "bad.md", b"\xff\xfe\xfa")
    assert count_rows(conn, "documents") == 0


def test_broken_pdf_is_rejected(conn, embedder):
    with pytest.raises(IngestError):
        ingest_file(conn, embedder, "t1", "bad.pdf", b"not a pdf at all")
    assert count_rows(conn, "documents") == 0


def test_unknown_extension_raises_value_error(conn, embedder):
    with pytest.raises(ValueError):
        ingest_file(conn, embedder, "t1", "notes.txt", b"hello")
