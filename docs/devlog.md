# Devlog

## Day 1, Dec 17

- Set up uv, ruff, pytest and CI with a pgvector service.
- Added a Docker Compose file for local Postgres with the vector extension.
- Wrote the schema: documents and chunks, a vector column, a keyword column, and indexes for both.
- Tests check that the schema can be applied twice, that a duplicate file is rejected within a tenant but allowed in another, that keyword and cosine search return the right chunk, and that deleting a document removes its chunks.
- Next: parse Markdown and HTML, then chunk.

## Day 2, Dec 17

- Parsed Markdown and HTML into heading blocks and text blocks.
- Fenced code stays whole. Scripts, styles and the page head are skipped in HTML.
- Chunked by heading with a 300 word cap. Each chunk keeps its heading path.
- Long paragraphs split at lines, then sentences, then word windows.
- A test checks that no word is lost or reordered at five different caps.
- Next: PDF parsing, tables as whole chunks, embeddings and the ingest endpoint.
