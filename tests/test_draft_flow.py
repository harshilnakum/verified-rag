import json
import os
import re

import pytest

from fakes import HashEmbedder, OverlapReranker, ScriptedLlm
from verified_rag.chunk import Chunk
from verified_rag.claims import extract_claims
from verified_rag.db import apply_schema, connect
from verified_rag.decompose import KIND_MULTI_HOP, decompose
from verified_rag.draft import draft_answer
from verified_rag.evidence import gather_evidence
from verified_rag.retrieve import STATUS_OK, STATUS_REFUSED, retrieve
from verified_rag.store import checksum_of, save_document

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


def load(conn, tenant, name, texts):
    embedder = HashEmbedder()
    chunks = []
    for i in range(len(texts)):
        words = texts[i].split()
        chunks.append(
            Chunk(
                source=name,
                position=i,
                heading_path=(),
                text=texts[i],
                word_count=len(words),
            )
        )
    vectors = embedder.embed_documents(texts)
    checksum = checksum_of((tenant + name).encode("utf-8"))
    save_document(conn, tenant, name, "markdown", checksum, chunks, vectors)


def searcher(conn, tenant):
    def search_one(query):
        return retrieve(conn, HashEmbedder(), OverlapReranker(), tenant, query)

    return search_one


def cite_first_chunk_of_each_sentence(messages):
    user = messages[1]["content"]
    ids = re.findall(r'<chunk id="([^"]+)"', user)
    return (
        "Pro refunds last 30 days ["
        + ids[0]
        + "]. Free refunds last 7 days ["
        + ids[1]
        + "]."
    )


@needs_database
def test_multi_hop_question_goes_from_plan_to_claims(conn):
    load(conn, "t1", "pro.md", ["pro plan refund window is thirty days"])
    load(conn, "t1", "free.md", ["free plan refund window is seven days"])
    plan = json.dumps(
        {
            "kind": "MULTI_HOP",
            "sub_queries": ["pro plan refund window", "free plan refund window"],
        }
    )
    llm = ScriptedLlm([plan, cite_first_chunk_of_each_sentence])
    question = "Which plan has the longer refund window?"
    decomposition = decompose(llm, question)
    assert decomposition.kind == KIND_MULTI_HOP

    evidence = gather_evidence(searcher(conn, "t1"), decomposition.sub_queries)
    assert evidence.status == STATUS_OK
    assert len(evidence.hits) == 2

    draft = draft_answer(llm, question, evidence.hits, evidence.unanswered)
    valid_ids = []
    for hit in evidence.hits:
        valid_ids.append(hit.chunk_id)
    claims = extract_claims(draft.text, valid_ids)
    assert len(claims) == 2
    assert claims[0].chunk_ids == [evidence.hits[0].chunk_id]
    assert claims[1].chunk_ids == [evidence.hits[1].chunk_id]
    assert claims[0].checkable and claims[1].checkable


@needs_database
def test_unrelated_question_stops_before_any_draft(conn):
    load(conn, "t1", "pro.md", ["pro plan refund window is thirty days"])
    llm = ScriptedLlm([json.dumps({"kind": "SIMPLE", "sub_queries": ["x"]})])
    decomposition = decompose(llm, "hardware warranty length")
    evidence = gather_evidence(searcher(conn, "t1"), decomposition.sub_queries)
    assert evidence.status == STATUS_REFUSED
    assert len(llm.calls) == 1


@needs_database
def test_failed_decomposition_still_reaches_the_evidence(conn):
    load(conn, "t1", "pro.md", ["pro plan refund window is thirty days"])
    llm = ScriptedLlm(["not json at all"])
    decomposition = decompose(llm, "pro plan refund window")
    assert decomposition.failed is True
    evidence = gather_evidence(searcher(conn, "t1"), decomposition.sub_queries)
    assert evidence.status == STATUS_OK
