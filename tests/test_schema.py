import os

import psycopg
import pytest

from verified_rag.db import apply_schema, connect

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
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


def add_document(conn, tenant, checksum):
    row = conn.execute(
        "INSERT INTO documents "
        "(tenant_id, filename, source_type, checksum_sha256) "
        "VALUES (%s, 'a.md', 'md', %s) RETURNING doc_id",
        (tenant, checksum),
    ).fetchone()
    return row[0]


def vector_text(first, size=384):
    values = [str(first)]
    for _ in range(size - 1):
        values.append("0")
    return "[" + ",".join(values) + "]"


def add_chunk(conn, doc_id, chunk_id, content, first=0.0):
    conn.execute(
        "INSERT INTO chunks "
        "(chunk_id, doc_id, tenant_id, content, token_count, "
        "embedding) VALUES (%s, %s, 't1', %s, 5, %s::vector)",
        (chunk_id, doc_id, content, vector_text(first)),
    )


def test_apply_schema_twice_is_safe(conn):
    apply_schema(conn)
    apply_schema(conn)


def test_duplicate_checksum_in_same_tenant_is_rejected(conn):
    add_document(conn, "t1", "abc")
    with pytest.raises(psycopg.errors.UniqueViolation):
        add_document(conn, "t1", "abc")


def test_same_checksum_in_other_tenant_is_allowed(conn):
    first = add_document(conn, "t1", "abc")
    second = add_document(conn, "t2", "abc")
    assert first != second


def test_bad_source_type_is_rejected(conn):
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "INSERT INTO documents "
            "(tenant_id, filename, source_type, checksum_sha256) "
            "VALUES ('t1', 'a.doc', 'doc', 'x')"
        )


def test_generated_tsv_supports_full_text_search(conn):
    doc_id = add_document(conn, "t1", "abc")
    add_chunk(conn, doc_id, "doc1_p1_c01", "Revenue grew in 2024")
    add_chunk(conn, doc_id, "doc1_p1_c02", "Costs fell sharply")
    query = """
    SELECT chunk_id FROM chunks
    WHERE tsv @@ plainto_tsquery('english', 'revenue')
    """
    rows = conn.execute(query).fetchall()
    assert rows == [("doc1_p1_c01",)]


def test_cosine_search_returns_nearest_chunk(conn):
    doc_id = add_document(conn, "t1", "abc")
    add_chunk(conn, doc_id, "near", "near text", first=1.0)
    add_chunk(conn, doc_id, "far", "far text", first=-1.0)
    query = """
    SELECT chunk_id FROM chunks
    ORDER BY embedding <=> %s::vector LIMIT 1
    """
    row = conn.execute(query, (vector_text(0.9),)).fetchone()
    assert row[0] == "near"


def test_deleting_document_removes_its_chunks(conn):
    doc_id = add_document(conn, "t1", "abc")
    add_chunk(conn, doc_id, "doc1_p1_c01", "some text")
    conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
    row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert row[0] == 0


def test_chunk_needs_positive_token_count(conn):
    doc_id = add_document(conn, "t1", "abc")
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "INSERT INTO chunks "
            "(chunk_id, doc_id, tenant_id, content, token_count) "
            "VALUES ('c', %s, 't1', 'text', 0)",
            (doc_id,),
        )
