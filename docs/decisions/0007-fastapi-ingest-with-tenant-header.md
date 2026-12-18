# 0007: FastAPI ingest endpoint with a tenant header

## Decision

POST /ingest takes one uploaded file and an X-Tenant-ID header. The tenant id may use letters, digits, dot, dash and underscore, up to 64 characters. The file type comes from its name: Markdown, HTML or PDF. The limit is 20 MB.

A new file returns 201 with the document id, chunk count and table count. A file that this tenant already uploaded returns 200 with duplicate set to true and the old document id. Errors use plain codes: 400 bad tenant or name, 413 too large, 415 wrong type, 422 empty file, no text found, bad UTF-8 or a PDF that cannot be read.

All checks run before any database connection is opened. A duplicate is found before embedding so a repeat upload costs one query.

## Why

A header keeps routing data out of the file body, and a real auth layer can later replace it without changing the body. Separate codes let a client tell its own mistake from a server problem. Idempotent uploads make retries safe.

## Options considered

- A tenant field in the form. Simple, but it mixes routing with content.
- One fixed tenant. Simplest, but the tenant columns would be unused.
- Flask or plain http.server. See the framework choice below.

FastAPI was chosen for typed responses, built-in upload handling and a test client. It matches the sample service in pr-behavior-diff.

## Downside

The header is trusted as given. Any caller can claim any tenant until auth is added. The whole file is read into memory, which is fine at 20 MB and not for large archives. Embedding runs inside the request, so a big PDF makes the call slow. A queue and a status endpoint would fix that and are not built.
