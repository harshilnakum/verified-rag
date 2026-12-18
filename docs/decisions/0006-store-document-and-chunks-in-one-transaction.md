# 0006: One transaction per document, ids from the content

## Decision

A document and all its chunks are written in one transaction. If any chunk fails, nothing is kept. The chunk id is the first 24 hex characters of a SHA-256 over the tenant, the file checksum and the chunk position. A file is a duplicate when its tenant and checksum already exist, and that check runs before embedding so no time is spent on a repeat upload.

## Why

A half stored document would answer questions from part of the text and nobody would notice. All or nothing is easy to reason about.

Ids from the content make re-ingest repeatable. The tenant is part of the seed because the same file in two tenants must not collide on the primary key.

## Options considered

- A random UUID per chunk. Simple, but the same file would get new ids on every ingest and traces could not be compared.
- One transaction per chunk. Faster to fail, but leaves partial documents.
- Bulk COPY. Faster for large files, but harder to read and not needed at this size.

## Downside

Long documents hold one transaction open while rows are inserted. The check for a duplicate and the insert are not atomic, so two parallel uploads of the same file can both pass the check. The unique index then rejects the second one with an error. The token_count column stores the word count for now, since a real token count needs the model tokenizer.
