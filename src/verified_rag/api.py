import re
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder
from verified_rag.ingest import IngestError, ingest_file
from verified_rag.llm import LlmError, client_from_env
from verified_rag.parse import detect_format
from verified_rag.pipeline import PipelineError, answer_question
from verified_rag.rerank import Reranker
from verified_rag.retrieve import retrieve
from verified_rag.trace import TraceRecorder
from verified_rag.traces import STATUS_ERROR, load_trace, save_trace

MAX_QUESTION_CHARS = 1000


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def create_app(
    database_url=None,
    embedder=None,
    prepare_database=True,
    client=None,
    reranker=None,
):
    if embedder is None:
        embedder = Embedder()
    models = {"client": client, "reranker": reranker}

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

    @app.post("/query")
    def query(
        body: QueryRequest,
        x_tenant_id: Annotated[str, Header()],
    ):
        check_tenant(x_tenant_id)
        question = body.question.strip()
        if question == "":
            raise HTTPException(status_code=422, detail="question is empty")
        llm = get_client(models)
        ranker = get_reranker(models)
        conn = connect(database_url)
        try:
            return run_query(conn, embedder, ranker, llm, x_tenant_id, question)
        finally:
            conn.close()

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: int, x_tenant_id: Annotated[str, Header()]):
        check_tenant(x_tenant_id)
        conn = connect(database_url)
        try:
            found = load_trace(conn, x_tenant_id, trace_id)
        finally:
            conn.close()
        if found is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return found

    return app


def get_client(models):
    if models["client"] is None:
        try:
            models["client"] = client_from_env()
        except LlmError as error:
            raise HTTPException(
                status_code=503, detail="the model is not configured"
            ) from error
    return models["client"]


def get_reranker(models):
    if models["reranker"] is None:
        models["reranker"] = Reranker()
    return models["reranker"]


def run_query(conn, embedder, reranker, llm, tenant_id, question):
    recorder = TraceRecorder()

    def search_one(text):
        return retrieve(conn, embedder, reranker, tenant_id, text)

    try:
        result = answer_question(llm, search_one, question, recorder)
    except PipelineError as error:
        trace_id = save_trace(conn, tenant_id, question, STATUS_ERROR, "", recorder)
        return JSONResponse(
            status_code=502,
            content={"detail": str(error), "trace_id": trace_id},
        )
    trace_id = save_trace(
        conn, tenant_id, question, result.status, result.answer, recorder, result
    )
    return query_response(result, trace_id)


def query_response(result, trace_id):
    claims = []
    for claim in result.claims:
        claims.append({"text": claim.text, "chunk_ids": claim.chunk_ids})
    return {
        "status": result.status,
        "answer": result.answer,
        "claims": claims,
        "citations": result.citations,
        "removed_count": len(result.removed),
        "retries": result.retries,
        "llm_requests": result.llm_requests,
        "trace_id": trace_id,
    }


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
