import os

import pytest
from fastapi.testclient import TestClient

import verified_rag.api as api
from fakes import FakeModel
from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)

MARKDOWN = b"# Guide\n\nFirst paragraph.\n\n## Setup\n\nSecond paragraph."


@pytest.fixture
def plain_client():
    app = api.create_app(
        database_url="postgresql://nobody@127.0.0.1:1/none",
        embedder=Embedder(FakeModel()),
        prepare_database=False,
    )
    return TestClient(app)


@pytest.fixture
def client():
    connection = connect(DATABASE_URL)
    connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
    connection.execute("DROP TABLE IF EXISTS documents CASCADE")
    apply_schema(connection)
    connection.close()
    app = api.create_app(database_url=DATABASE_URL, embedder=Embedder(FakeModel()))
    with TestClient(app) as test_client:
        yield test_client


def upload(client, name, data, tenant="t1"):
    headers = {}
    if tenant is not None:
        headers["X-Tenant-ID"] = tenant
    return client.post("/ingest", files={"file": (name, data)}, headers=headers)


def test_health(plain_client):
    response = plain_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_tenant_header_is_rejected(plain_client):
    response = upload(plain_client, "a.md", MARKDOWN, tenant=None)
    assert response.status_code == 422


def test_bad_tenant_id_is_rejected(plain_client):
    response = upload(plain_client, "a.md", MARKDOWN, tenant="bad tenant!")
    assert response.status_code == 400


def test_tenant_id_too_long_is_rejected(plain_client):
    response = upload(plain_client, "a.md", MARKDOWN, tenant="x" * 65)
    assert response.status_code == 400


def test_unsupported_file_type_is_rejected(plain_client):
    response = upload(plain_client, "notes.txt", b"hello")
    assert response.status_code == 415


def test_empty_file_is_rejected(plain_client):
    response = upload(plain_client, "a.md", b"")
    assert response.status_code == 422


def test_large_file_is_rejected(plain_client, monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    response = upload(plain_client, "a.md", b"x" * 11)
    assert response.status_code == 413


def test_missing_file_is_rejected(plain_client):
    response = plain_client.post("/ingest", headers={"X-Tenant-ID": "t1"})
    assert response.status_code == 422


@needs_database
def test_new_file_returns_created(client):
    response = upload(client, "guide.md", MARKDOWN)
    assert response.status_code == 201
    body = response.json()
    assert body["chunks"] == 2
    assert body["tables"] == 0
    assert body["duplicate"] is False
    assert body["filename"] == "guide.md"


@needs_database
def test_same_file_returns_ok_and_duplicate(client):
    first = upload(client, "guide.md", MARKDOWN).json()
    response = upload(client, "again.md", MARKDOWN)
    assert response.status_code == 200
    body = response.json()
    assert body["duplicate"] is True
    assert body["doc_id"] == first["doc_id"]


@needs_database
def test_file_without_text_returns_unprocessable(client):
    response = upload(client, "blank.md", b"   \n\n  ")
    assert response.status_code == 422


@needs_database
def test_broken_pdf_returns_unprocessable(client):
    response = upload(client, "bad.pdf", b"not a pdf")
    assert response.status_code == 422
