import re
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Response, UploadFile

from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder
from verified_rag.ingest import IngestError, ingest_file
from verified_rag.parse import detect_format


def create_app(database_url=None, embedder=None, prepare_database=True):
    if embedder is None:
        embedder = Embedder()

    @asynccontextmanager
    async def lifespan(app):
        if prepare_database:
            conn = connect(database_url)
            apply_schema(conn)
            conn.close()
        yield

    app = FastAPI(title="verified-rag", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ingest")
    def ingest(
        file: UploadFile,
        response: Response,
        x_tenant_id: Annotated[str, Header()],
    ):
        check_tenant(x_tenant_id)
        filename = check_filename(file.filename)
        data = read_upload(file)
        conn = connect(database_url)
        try:
            result = run_ingest(conn, embedder, x_tenant_id, filename, data)
        finally:
            conn.close()
        if not result.duplicate:
            response.status_code = 201
        return {
            "doc_id": result.doc_id,
            "filename": filename,
            "chunks": result.chunks,
            "tables": result.tables,
            "duplicate": result.duplicate,
        }

    return app


def run_ingest(conn, embedder, tenant_id, filename, data):
    try:
        return ingest_file(conn, embedder, tenant_id, filename, data)
    except IngestError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def check_tenant(tenant_id):
    if TENANT_PATTERN.match(tenant_id) is None:
        raise HTTPException(status_code=400, detail="bad tenant id")


def check_filename(name):
    if name is None or name.strip() == "":
        raise HTTPException(status_code=400, detail="file name is missing")
    try:
        detect_format(name)
    except ValueError as error:
        raise HTTPException(status_code=415, detail="unsupported file type") from error
    return name


def read_upload(file):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="file is too large")
    if len(data) == 0:
        raise HTTPException(status_code=422, detail="file is empty")
    return data


TENANT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_BYTES = 20 * 1024 * 1024
