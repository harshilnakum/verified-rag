# 0001: One Postgres for vectors and keyword search

## Decision

Chunks live in one Postgres table. The vector column has 384 dimensions and an HNSW index with cosine distance. A generated keyword column has a GIN index. Both searches run in SQL.

## Why

Hybrid search needs both rankings for the same chunks. One table means one write per chunk and no sync job between two stores. The 384 dimensions match the local embedding model, so no document text leaves the machine. Each document and chunk carries a tenant id, and a document is unique per tenant by its checksum, so uploading the same file twice does nothing.

## Options considered

- A separate vector database plus a separate search engine. Each is stronger alone, but two stores must be kept in sync and run in Docker on a small laptop.
- Vectors only, no keyword search. Simpler, but exact terms like part numbers and names are missed.

## Downside

HNSW recall and speed need tuning as the table grows. Postgres full-text ranking is weaker than a dedicated search engine, so BM25 quality is a limit to measure in the evaluation.
