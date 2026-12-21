import os

import pytest

from fakes import FixedReranker, OverlapReranker
from verified_rag.chunk import Chunk
from verified_rag.db import apply_schema, connect
from verified_rag.embed import DIMENSIONS
from verified_rag.retrieve import (
    STATUS_OK,
    STATUS_REFUSED,
    retrieve,
    select_evidence,
)
from verified_rag.search import Hit
from verified_rag.store import checksum_of, save_document

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)


class AxisEmbedder:
    def embed_query(self, text):
        values = [0.0] * DIMENSIONS
        values[0] = 1.0
        return values


@pytest.fixture
def conn():
    connection = connect(DATABASE_URL)
    connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
    connection.execute("DROP TABLE IF EXISTS documents CASCADE")
    apply_schema(connection)
    yield connection
    connection.close()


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


def hits_named(names):
    hits = []
    for name in names:
        hits.append(make_hit(name))
    return hits


def ids_of(hits):
    ids = []
    for hit in hits:
        ids.append(hit.chunk_id)
    return ids


def test_keeps_chunks_at_or_above_the_threshold():
    reranker = FixedReranker([0.9, 0.2, 0.19])
    result = select_evidence(reranker, "q", hits_named("abc"))
    assert result.status == STATUS_OK
    assert ids_of(result.hits) == ["a", "b"]


def test_a_score_of_exactly_point_two_is_kept():
    result = select_evidence(FixedReranker([0.2]), "q", hits_named("a"))
    assert result.status == STATUS_OK


def test_refuses_when_every_score_is_below_the_threshold():
    reranker = FixedReranker([0.19, 0.05, 0.1])
    result = select_evidence(reranker, "q", hits_named("abc"))
    assert result.status == STATUS_REFUSED
    assert result.hits == []
    assert result.best_score == 0.19
    assert result.candidates == 3


def test_keeps_at_most_six():
    reranker = FixedReranker([0.9] * 10)
    result = select_evidence(reranker, "q", hits_named("abcdefghij"))
    assert len(result.hits) == 6


def test_keeps_the_six_best_not_the_first_six():
    scores = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.9, 0.8]
    result = select_evidence(FixedReranker(scores), "q", hits_named("abcdefgh"))
    assert ids_of(result.hits)[:2] == ["g", "h"]


def test_results_are_sorted_best_first():
    result = select_evidence(FixedReranker([0.4, 0.8, 0.6]), "q", hits_named("abc"))
    assert ids_of(result.hits) == ["b", "c", "a"]
    assert result.best_score == 0.8


def test_keep_and_threshold_can_be_changed():
    reranker = FixedReranker([0.9, 0.6, 0.4])
    result = select_evidence(reranker, "q", hits_named("abc"), 2, 0.5)
    assert ids_of(result.hits) == ["a", "b"]


def test_no_candidates_is_a_refusal_without_calling_the_reranker():
    class Boom:
        def score(self, query, texts):
            raise AssertionError("must not be called")

    result = select_evidence(Boom(), "q", [])
    assert result.status == STATUS_REFUSED
    assert result.candidates == 0
    assert result.best_score == 0.0


def load(conn, tenant, name, texts):
    chunks = []
    vectors = []
    for i in range(len(texts)):
        words = texts[i].split()
        chunks.append(
            Chunk(
                source="s",
                position=i,
                heading_path=(),
                text=texts[i],
                word_count=len(words),
            )
        )
        values = [0.0] * DIMENSIONS
        values[i] = 1.0
        vectors.append(values)
    checksum = checksum_of((tenant + name).encode("utf-8"))
    save_document(conn, tenant, name, "markdown", checksum, chunks, vectors)


@needs_database
def test_retrieve_returns_the_relevant_chunk_first(conn):
    texts = [
        "refund window is thirty days",
        "shipping takes five days",
        "holiday notice for staff",
    ]
    load(conn, "t1", "a.md", texts)
    result = retrieve(conn, AxisEmbedder(), OverlapReranker(), "t1", "refund window")
    assert result.status == STATUS_OK
    assert result.hits[0].content == "refund window is thirty days"
    assert result.hits[0].rerank_score > 0.0


@needs_database
def test_retrieve_refuses_when_nothing_is_relevant(conn):
    load(conn, "t1", "a.md", ["refund window is thirty days"])
    result = retrieve(
        conn, AxisEmbedder(), OverlapReranker(), "t1", "hardware warranty"
    )
    assert result.status == STATUS_REFUSED
    assert result.hits == []


@needs_database
def test_retrieve_for_a_tenant_with_no_documents_refuses(conn):
    load(conn, "t1", "a.md", ["refund"])
    result = retrieve(conn, AxisEmbedder(), OverlapReranker(), "other", "refund")
    assert result.status == STATUS_REFUSED
    assert result.candidates == 0


@needs_database
def test_retrieve_with_a_blank_question_refuses(conn):
    load(conn, "t1", "a.md", ["refund"])
    result = retrieve(conn, AxisEmbedder(), OverlapReranker(), "t1", "   ")
    assert result.status == STATUS_REFUSED


@needs_database
def test_retrieve_never_returns_another_tenants_chunk(conn):
    load(conn, "t1", "a.md", ["refund window is thirty days"])
    load(conn, "t2", "b.md", ["refund window is ninety days"])
    result = retrieve(conn, AxisEmbedder(), OverlapReranker(), "t1", "refund window")
    assert len(result.hits) == 1
    assert result.hits[0].filename == "a.md"
