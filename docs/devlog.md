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

## Day 3, Dec 19

- Added PDF parsing with pdfplumber. Fonts decide headings, line gaps decide paragraphs, ruled tables are read as rows.
- Tables are written as Markdown pipe tables and kept as one chunk, even above the word cap.
- Chunks now carry a page number and an is_table flag. Text chunks split at a page change.
- Tests build real PDFs with reportlab: headings, two heading sizes, wrapped lines, tables, page order and a blank file.
- Known gaps: no header or footer removal, no hyphen joining, tables without lines are text.
- Added local embeddings with fastembed and bge-small. Vectors are normalized and queries get the bge prefix.
- Added the store: one transaction per document, chunk ids from a hash, duplicate files found by tenant and checksum.
- Started a local Postgres with pgvector in the workspace, so the 8 schema tests and the new store tests ran for real. 95 tests pass.
- The real model could not be downloaded here. Its test runs in CI and caches the model.
- Next: the ingest endpoint that ties parse, chunk, embed and store together.
