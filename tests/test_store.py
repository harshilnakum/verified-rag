import os

import psycopg
import pytest

from verified_rag.chunk import Chunk
from verified_rag.db import apply_schema, connect
from verified_rag.embed import DIMENSIONS, vector_literal
from verified_rag.store import (
    checksum_of,
    find_document,
    make_chunk_id,
    save_document,
    source_type_of,
)

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)


@pytest.fixture
def conn():
    connection = connect(DATABASE_URL)
    connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
    connection.execute("DROP TABLE IF EXISTS documents CASCADE")
    apply_schema(connection)
    yield connection
    connection.close()


def unit_vector(axis):
    values = [0.0] * DIMENSIONS
    values[axis] = 1.0
    return values


def make_chunk(position, text, path=(), page=0, table=False):
    return Chunk(
        source="s",
        position=position,
        heading_path=path,
        text=text,
        word_count=len(text.split()),
        page_number=page,
        is_table=table,
    )


def count_rows(conn, table):
    return conn.execute("SELECT count(*) FROM " + table).fetchone()[0]


def test_checksum_is_sha256_hex():
    text = checksum_of(b"abc")
    assert text.startswith("ba7816bf8f01cfea")
    assert len(text) == 64


def test_source_type_mapping():
    assert source_type_of("markdown") == "md"
    assert source_type_of("html") == "html"
    assert source_type_of("pdf") == "pdf"
    with pytest.raises(ValueError):
        source_type_of("docx")


def test_chunk_id_is_stable_and_distinct():
    first = make_chunk_id("t1", "abc", 0)
    assert first == make_chunk_id("t1", "abc", 0)
    assert first != make_chunk_id("t1", "abc", 1)
    assert first != make_chunk_id("t2", "abc", 0)
    assert first != make_chunk_id("t1", "abd", 0)
    assert len(first) == 24


@needs_database
def test_save_document_stores_document_and_chunks(conn):
    chunks = [
        make_chunk(0, "alpha beta", ("A", "B"), page=2),
        make_chunk(1, "| x |\n| --- |\n| 1 |", ("A",), page=3, table=True),
        make_chunk(2, "plain text"),
    ]
    vectors = [unit_vector(0), unit_vector(1), unit_vector(2)]
    doc_id = save_document(conn, "t1", "a.pdf", "pdf", "sum1", chunks, vectors)
    row = conn.execute(
        "SELECT tenant_id, filename, source_type, checksum_sha256 "
        "FROM documents WHERE doc_id = %s",
        (doc_id,),
    ).fetchone()
    assert row == ("t1", "a.pdf", "pdf", "sum1")
    rows = conn.execute(
        "SELECT section_path, page_number, is_table, content, token_count "
        "FROM chunks WHERE doc_id = %s ORDER BY chunk_id",
        (doc_id,),
    ).fetchall()
    assert len(rows) == 3
    by_content = {}
    for item in rows:
        by_content[item[3]] = item
    first = by_content["alpha beta"]
    assert first == ("A > B", 2, False, "alpha beta", 2)
    table = by_content["| x |\n| --- |\n| 1 |"]
    assert table[1] == 3
    assert table[2] is True
    plain = by_content["plain text"]
    assert plain[0] == ""
    assert plain[1] is None


@needs_database
def test_find_document_by_tenant_and_checksum(conn):
    assert find_document(conn, "t1", "sum1") is None
    chunks = [make_chunk(0, "one")]
    doc_id = save_document(
        conn, "t1", "a.md", "markdown", "sum1", chunks, [unit_vector(0)]
    )
    assert find_document(conn, "t1", "sum1") == doc_id
    assert find_document(conn, "t2", "sum1") is None


@needs_database
def test_same_file_twice_in_one_tenant_is_rejected(conn):
    chunks = [make_chunk(0, "one")]
    vectors = [unit_vector(0)]
    save_document(conn, "t1", "a.md", "markdown", "sum1", chunks, vectors)
    with pytest.raises(psycopg.errors.UniqueViolation):
        save_document(conn, "t1", "b.md", "markdown", "sum1", chunks, vectors)
    assert count_rows(conn, "documents") == 1
    assert count_rows(conn, "chunks") == 1


@needs_database
def test_same_file_in_two_tenants_is_allowed(conn):
    chunks = [make_chunk(0, "one")]
    vectors = [unit_vector(0)]
    save_document(conn, "t1", "a.md", "markdown", "sum1", chunks, vectors)
    save_document(conn, "t2", "a.md", "markdown", "sum1", chunks, vectors)
    assert count_rows(conn, "documents") == 2
    assert count_rows(conn, "chunks") == 2


@needs_database
def test_bad_vector_rolls_back_the_whole_document(conn):
    chunks = [make_chunk(0, "one"), make_chunk(1, "two")]
    vectors = [unit_vector(0), [1.0, 2.0]]
    with pytest.raises(psycopg.Error):
        save_document(conn, "t1", "a.md", "markdown", "sum1", chunks, vectors)
    assert count_rows(conn, "documents") == 0
    assert count_rows(conn, "chunks") == 0


@needs_database
def test_length_mismatch_is_rejected_before_writing(conn):
    chunks = [make_chunk(0, "one")]
    with pytest.raises(ValueError):
        save_document(conn, "t1", "a.md", "markdown", "sum1", chunks, [])
    assert count_rows(conn, "documents") == 0


@needs_database
def test_unknown_format_is_rejected_before_writing(conn):
    chunks = [make_chunk(0, "one")]
    with pytest.raises(ValueError):
        save_document(conn, "t1", "a.doc", "docx", "sum1", chunks, [unit_vector(0)])
    assert count_rows(conn, "documents") == 0


@needs_database
def test_stored_vectors_can_be_searched_by_cosine(conn):
    chunks = [make_chunk(0, "near"), make_chunk(1, "far")]
    vectors = [unit_vector(0), unit_vector(1)]
    save_document(conn, "t1", "a.md", "markdown", "sum1", chunks, vectors)
    query = vector_literal(unit_vector(0))
    row = conn.execute(
        "SELECT content FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1",
        (query,),
    ).fetchone()
    assert row[0] == "near"
