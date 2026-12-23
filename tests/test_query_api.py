import json
import os
import re

import pytest
from fastapi.testclient import TestClient

import verified_rag.api as api
from fakes import HashEmbedder, OverlapReranker, ScriptedLlm, verdict_json
from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder
from verified_rag.llm import LlmError
from verified_rag.pipeline import REFUSAL_TEXT, UNVERIFIED_TEXT

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)

QUESTION = "How long are pro refunds?"
PLAN = json.dumps({"kind": "SIMPLE", "sub_queries": [QUESTION]})
GUIDE = b"# Refunds\n\nPro refunds last 30 days. Free refunds last 7 days."


def cite_every_chunk(messages):
    ids = re.findall(r'<chunk id="([^"]+)"', messages[1]["content"])
    return "Pro refunds last 30 days. [" + ids[0] + "]"


def make_app(llm):
    return api.create_app(
        database_url=DATABASE_URL,
        embedder=HashEmbedder(),
        client=llm,
        reranker=OverlapReranker(),
    )


@pytest.fixture
def reset_database():
    connection = connect(DATABASE_URL)
    connection.execute("DROP TABLE IF EXISTS query_traces")
    connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
    connection.execute("DROP TABLE IF EXISTS documents CASCADE")
    apply_schema(connection)
    connection.close()


def started(llm):
    return TestClient(make_app(llm))


def upload(client, tenant="t1", name="guide.md", data=GUIDE):
    response = client.post(
        "/ingest",
        files={"file": (name, data)},
        headers={"X-Tenant-ID": tenant},
    )
    assert response.status_code == 201


def ask(client, question=QUESTION, tenant="t1"):
    return client.post(
        "/query",
        json={"question": question},
        headers={"X-Tenant-ID": tenant},
    )


@pytest.fixture
def plain_client():
    app = api.create_app(
        database_url="postgresql://nobody@127.0.0.1:1/none",
        embedder=Embedder(HashEmbedder()),
        prepare_database=False,
        client=ScriptedLlm([]),
        reranker=OverlapReranker(),
    )
    return TestClient(app)


def test_query_needs_a_tenant_header(plain_client):
    response = plain_client.post("/query", json={"question": "x"})
    assert response.status_code == 422


def test_query_rejects_a_bad_tenant(plain_client):
    response = ask(plain_client, tenant="bad tenant!")
    assert response.status_code == 400


@pytest.mark.parametrize(
    "body",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"q": "x"}],
)
def test_query_rejects_bad_questions(plain_client, body):
    response = plain_client.post("/query", json=body, headers={"X-Tenant-ID": "t1"})
    assert response.status_code == 422


def test_query_without_a_model_setting_says_so(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    app = api.create_app(
        database_url="postgresql://nobody@127.0.0.1:1/none",
        embedder=HashEmbedder(),
        prepare_database=False,
        reranker=OverlapReranker(),
    )
    response = ask(TestClient(app))
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


@needs_database
def test_a_supported_answer_comes_back_with_citations_and_a_trace(reset_database):
    llm = ScriptedLlm([PLAN, cite_every_chunk, verdict_json()])
    with started(llm) as client:
        upload(client)
        response = ask(client)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ANSWERED"
        assert data["answer"].startswith("Pro refunds last 30 days. [")
        assert data["claims"][0]["text"] == "Pro refunds last 30 days."
        assert data["citations"][0]["filename"] == "guide.md"
        assert data["removed_count"] == 0
        assert data["retries"] == 0
        assert "steps" not in data
        trace = client.get(
            "/traces/" + str(data["trace_id"]), headers={"X-Tenant-ID": "t1"}
        ).json()
        names = []
        for step in trace["steps"]:
            names.append(step["step"])
        assert names == ["plan", "evidence", "draft", "claims", "verify", "final"]
        assert trace["question"] == QUESTION
        assert trace["status"] == "ANSWERED"
        assert trace["answer"] == data["answer"]


@needs_database
def test_a_question_with_no_evidence_is_refused_and_traced(reset_database):
    llm = ScriptedLlm([json.dumps({"kind": "SIMPLE", "sub_queries": ["x"]})])
    with started(llm) as client:
        upload(client)
        response = ask(client, "hardware warranty length")
        data = response.json()
        assert response.status_code == 200
        assert data["status"] == "REFUSED_NO_EVIDENCE"
        assert data["answer"] == REFUSAL_TEXT
        assert data["citations"] == []
        trace = client.get(
            "/traces/" + str(data["trace_id"]), headers={"X-Tenant-ID": "t1"}
        ).json()
        assert trace["status"] == "REFUSED_NO_EVIDENCE"


@needs_database
def test_another_tenant_cannot_see_documents_or_traces(reset_database):
    llm = ScriptedLlm([PLAN, cite_every_chunk, verdict_json(), PLAN])
    with started(llm) as client:
        upload(client, tenant="t1")
        first = ask(client, tenant="t1").json()
        other = ask(client, tenant="t2").json()
        assert other["status"] == "REFUSED_NO_EVIDENCE"
        url = "/traces/" + str(first["trace_id"])
        assert client.get(url, headers={"X-Tenant-ID": "t2"}).status_code == 404
        assert client.get(url, headers={"X-Tenant-ID": "t1"}).status_code == 200


@needs_database
def test_unverified_claims_are_removed_and_not_returned(reset_database):
    draft = "Pro refunds last 30 days. [ID] Pro refunds last 90 days. [ID]"

    def two_claims(messages):
        ids = re.findall(r'<chunk id="([^"]+)"', messages[1]["content"])
        return draft.replace("ID", ids[0])

    replies = [
        PLAN,
        two_claims,
        verdict_json("SUPPORTED"),
        verdict_json("CONTRADICTED", "the guide says 30"),
        two_claims,
        verdict_json("SUPPORTED"),
        verdict_json("CONTRADICTED"),
    ]
    with started(ScriptedLlm(replies)) as client:
        upload(client)
        response = ask(client)
        data = response.json()
        assert data["status"] == "PARTIAL"
        assert data["removed_count"] == 1
        assert data["retries"] == 1
        assert "90 days" not in response.text
        trace = client.get(
            "/traces/" + str(data["trace_id"]), headers={"X-Tenant-ID": "t1"}
        ).json()
        assert "90 days" in json.dumps(trace["steps"])
        assert trace["retries"] == 1


@needs_database
def test_a_draft_that_cannot_be_checked_is_refused(reset_database):
    replies = [PLAN, cite_every_chunk, LlmError("down"), LlmError("down")]
    with started(ScriptedLlm(replies)) as client:
        upload(client)
        data = ask(client).json()
        assert data["status"] == "REFUSED_UNVERIFIED"
        assert data["answer"] == UNVERIFIED_TEXT


@needs_database
def test_a_draft_failure_is_a_502_with_a_saved_trace(reset_database):
    replies = [PLAN, LlmError("providers down")]
    with started(ScriptedLlm(replies)) as client:
        upload(client)
        response = ask(client)
        assert response.status_code == 502
        data = response.json()
        trace = client.get(
            "/traces/" + str(data["trace_id"]), headers={"X-Tenant-ID": "t1"}
        ).json()
        assert trace["status"] == "ERROR"
        assert trace["steps"][-1]["step"] == "error"


@needs_database
def test_an_unknown_trace_is_404(reset_database):
    with started(ScriptedLlm([])) as client:
        response = client.get("/traces/99999", headers={"X-Tenant-ID": "t1"})
        assert response.status_code == 404
        bad = client.get("/traces/abc", headers={"X-Tenant-ID": "t1"})
        assert bad.status_code == 422


def test_trace_lookup_rejects_a_bad_tenant(plain_client):
    response = plain_client.get("/traces/1", headers={"X-Tenant-ID": "bad tenant!"})
    assert response.status_code == 400
