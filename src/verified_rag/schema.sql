CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL
        CHECK (source_type IN ('pdf', 'md', 'html')),
    checksum_sha256 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, checksum_sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id BIGINT NOT NULL
        REFERENCES documents (doc_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    section_path TEXT NOT NULL DEFAULT '',
    page_number INTEGER,
    is_table BOOLEAN NOT NULL DEFAULT FALSE,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    embedding vector(384),
    tsv tsvector GENERATED ALWAYS AS
        (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_tsv_gin
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS chunks_tenant
    ON chunks (tenant_id);

CREATE INDEX IF NOT EXISTS chunks_doc
    ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS query_traces (
    trace_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    steps JSONB NOT NULL,
    retries INTEGER NOT NULL DEFAULT 0,
    llm_requests INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS query_traces_tenant
    ON query_traces (tenant_id, created_at DESC);
