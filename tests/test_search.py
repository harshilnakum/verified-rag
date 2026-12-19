import os

import pytest

from verified_rag.chunk import Chunk
from verified_rag.db import apply_schema, connect
from verified_rag.embed import DIMENSIONS
from verified_rag.search import (
    Hit,
    dense_search,
    fuse,
    keyword_search,
    search,
)
from verified_rag.store import checksum_of, save_document

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)


class AxisEmbedder:
    def __init__(self, axis):
        self.axis = axis

    def embed_query(self, text):
        return unit_vector(self.axis)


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


def make_chunk(position, text, page=0, table=False):
    return Chunk(
        source="s",
        position=position,
        heading_path=("Policy",),
        text=text,
        word_count=len(text.split()),
        page_number=page,
        is_table=table,
    )


def load(conn, tenant, name, items):
    chunks = []
    vectors = []
    for i in range(len(items)):
        text = items[i][0]
        axis = items[i][1]
        chunks.append(make_chunk(i, text))
        vectors.append(unit_vector(axis))
    checksum = checksum_of((tenant + name).encode("utf-8"))
    return save_document(conn, tenant, name, "markdown", checksum, chunks, vectors)


def make_hit(chunk_id):
    return Hit(
        chunk_id=chunk_id,
        doc_id=1,
        filename="a.md",
        section_path="",
        page_number=None,
        is_table=False,
        content="text",
    )


def ids_of(hits):
    ids = []
    for hit in hits:
        ids.append(hit.chunk_id)
    return ids


def test_fuse_with_only_dense_hits_uses_dense_weight():
    result = fuse([make_hit("a"), make_hit("b")], [])
    assert ids_of(result) == ["a", "b"]
    assert result[0].score == pytest.approx(0.6 / 61)
    assert result[1].score == pytest.approx(0.6 / 62)
    assert result[0].dense_rank == 1
    assert result[0].keyword_rank == 0


def test_fuse_with_only_keyword_hits_uses_keyword_weight():
    result = fuse([], [make_hit("a")])
    assert result[0].score == pytest.approx(0.4 / 61)
    assert result[0].keyword_rank == 1
    assert result[0].dense_rank == 0


def test_fuse_adds_scores_of_a_chunk_found_by_both():
    result = fuse([make_hit("a")], [make_hit("a")])
    assert len(result) == 1
    assert result[0].score == pytest.approx(1.0 / 61)
    assert result[0].dense_rank == 1
    assert result[0].keyword_rank == 1


def test_fuse_ranks_chunk_found_by_both_above_top_dense_only():
    dense = [make_hit("a"), make_hit("b")]
    keyword = [make_hit("b")]
    result = fuse(dense, keyword)
    assert ids_of(result) == ["b", "a"]
    assert result[0].score == pytest.approx(0.6 / 62 + 0.4 / 61)


def test_fuse_breaks_ties_by_chunk_id():
    dense = [make_hit("z")]
    keyword = [make_hit("a")]
    result = fuse(dense, keyword, dense_weight=1.0, keyword_weight=1.0)
    assert ids_of(result) == ["a", "z"]


def test_fuse_with_nothing_returns_empty_list():
    assert fuse([], []) == []


def test_fuse_accepts_other_weights_and_k():
    dense = [make_hit("a")]
    keyword = [make_hit("b")]
    result = fuse(dense, keyword, k=0, dense_weight=1, keyword_weight=2)
    assert ids_of(result) == ["b", "a"]
    assert result[0].score == pytest.approx(2.0)
    assert result[1].score == pytest.approx(1.0)


@needs_database
def test_dense_search_returns_nearest_first(conn):
    load(conn, "t1", "a.md", [("alpha", 0), ("beta", 1), ("gamma", 2)])
    hits = dense_search(conn, "t1", unit_vector(1))
    assert hits[0].content == "beta"
    assert len(hits) == 3


@needs_database
def test_dense_search_respects_limit(conn):
    load(conn, "t1", "a.md", [("alpha", 0), ("beta", 1), ("gamma", 2)])
    hits = dense_search(conn, "t1", unit_vector(0), limit=2)
    assert len(hits) == 2
    assert hits[0].content == "alpha"


@needs_database
def test_dense_search_never_crosses_tenants(conn):
    load(conn, "t1", "a.md", [("alpha", 0)])
    load(conn, "t2", "b.md", [("beta", 0)])
    hits = dense_search(conn, "t1", unit_vector(0))
    assert ids_of(hits) == ids_of(hits[:1])
    assert hits[0].content == "alpha"
    assert len(hits) == 1


@needs_database
def test_dense_search_with_unknown_tenant_is_empty(conn):
    load(conn, "t1", "a.md", [("alpha", 0)])
    assert dense_search(conn, "nobody", unit_vector(0)) == []


@needs_database
def test_dense_search_fills_hit_fields(conn):
    load(conn, "t1", "rules.md", [("alpha text", 0)])
    hit = dense_search(conn, "t1", unit_vector(0))[0]
    assert hit.filename == "rules.md"
    assert hit.section_path == "Policy"
    assert hit.page_number is None
    assert hit.is_table is False
    assert len(hit.chunk_id) == 24


@needs_database
def test_keyword_search_matches_word_forms(conn):
    load(conn, "t1", "a.md", [("Customers get refunds quickly", 0)])
    hits = keyword_search(conn, "t1", "refund")
    assert len(hits) == 1


@needs_database
def test_keyword_search_matches_when_only_one_word_hits(conn):
    load(conn, "t1", "a.md", [("The refund window is 30 days", 0)])
    hits = keyword_search(conn, "t1", "what is the refund deadline")
    assert len(hits) == 1


@needs_database
def test_keyword_search_ranks_more_matched_words_first(conn):
    items = [
        ("Shipping takes five days", 0),
        ("Refund window is thirty days", 1),
        ("Refund requests are free", 2),
    ]
    load(conn, "t1", "a.md", items)
    hits = keyword_search(conn, "t1", "refund window days")
    assert hits[0].content == "Refund window is thirty days"
    assert len(hits) == 3


@needs_database
def test_keyword_search_with_only_stop_words_is_empty(conn):
    load(conn, "t1", "a.md", [("the and of", 0)])
    assert keyword_search(conn, "t1", "what is the") == []


@needs_database
def test_keyword_search_with_blank_query_is_empty(conn):
    load(conn, "t1", "a.md", [("refund", 0)])
    assert keyword_search(conn, "t1", "   ") == []


@needs_database
def test_keyword_search_survives_quotes_and_symbols(conn):
    load(conn, "t1", "a.md", [("refund policy", 0)])
    hits = keyword_search(conn, "t1", "refund' & (policy | !x) :*")
    assert len(hits) == 1


@needs_database
def test_keyword_search_never_crosses_tenants(conn):
    load(conn, "t1", "a.md", [("refund", 0)])
    load(conn, "t2", "b.md", [("refund", 0)])
    hits = keyword_search(conn, "t2", "refund")
    assert len(hits) == 1
    assert hits[0].filename == "b.md"


@needs_database
def test_keyword_search_respects_limit(conn):
    items = [("refund one", 0), ("refund two", 1), ("refund three", 2)]
    load(conn, "t1", "a.md", items)
    assert len(keyword_search(conn, "t1", "refund", limit=2)) == 2


@needs_database
def test_keyword_search_finds_table_cells(conn):
    chunk = make_chunk(0, "| plan | price |\n| pro | 49 |", page=3, table=True)
    checksum = checksum_of(b"table")
    vectors = [unit_vector(0)]
    save_document(conn, "t1", "p.pdf", "pdf", checksum, [chunk], vectors)
    hit = keyword_search(conn, "t1", "pro 49")[0]
    assert hit.is_table is True
    assert hit.page_number == 3


@needs_database
def test_search_puts_chunk_found_by_both_first(conn):
    items = [
        ("Refund window is thirty days", 0),
        ("Shipping takes five days", 1),
        ("Refund requests are free", 2),
    ]
    load(conn, "t1", "a.md", items)
    hits = search(conn, AxisEmbedder(0), "t1", "refund window")
    assert hits[0].content == "Refund window is thirty days"
    assert hits[0].dense_rank == 1
    assert hits[0].keyword_rank == 1
    assert len(hits) == 3


@needs_database
def test_search_lists_each_chunk_once(conn):
    items = [("refund window", 0), ("refund days", 1)]
    load(conn, "t1", "a.md", items)
    hits = search(conn, AxisEmbedder(0), "t1", "refund")
    assert len(hits) == 2
    assert len(set(ids_of(hits))) == 2


@needs_database
def test_search_keeps_only_top_k(conn):
    items = [("refund a", 0), ("refund b", 1), ("refund c", 2)]
    load(conn, "t1", "a.md", items)
    hits = search(conn, AxisEmbedder(0), "t1", "refund", top_k=2)
    assert len(hits) == 2


@needs_database
def test_search_with_blank_query_is_empty(conn):
    load(conn, "t1", "a.md", [("refund", 0)])
    assert search(conn, AxisEmbedder(0), "t1", "  ") == []


@needs_database
def test_search_never_crosses_tenants(conn):
    load(conn, "t1", "a.md", [("refund", 0)])
    load(conn, "t2", "b.md", [("refund", 0)])
    hits = search(conn, AxisEmbedder(0), "t1", "refund")
    assert len(hits) == 1
    assert hits[0].filename == "a.md"


@needs_database
def test_keyword_hit_rescues_chunk_dense_search_misses(conn):
    items = [("holiday notice", 0), ("Refund window is thirty days", 9)]
    load(conn, "t1", "a.md", items)
    hits = search(conn, AxisEmbedder(0), "t1", "refund", limit=1)
    texts = []
    for hit in hits:
        texts.append(hit.content)
    assert "Refund window is thirty days" in texts
    assert "holiday notice" in texts
