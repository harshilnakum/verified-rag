# 0008: Dense search, keyword search and rank fusion

## Decision

Search runs two queries and merges them in Python.

Dense search orders a tenant's chunks by cosine distance to the query vector, using the pgvector `<=>` operator. Keyword search uses the stored tsvector column. The question is turned into a tsquery by Postgres, then every `&` is replaced by `|`, so a chunk matches when it has any of the stemmed words. Stop words are dropped by Postgres. Results are ordered by `ts_rank_cd`.

Each search returns up to 50 chunks. The two lists are fused with weighted Reciprocal Rank Fusion: each chunk gets `weight / (60 + rank)` from each list, with weight 0.6 for dense and 0.4 for keyword. A chunk found by both lists gets both parts. Ties are broken by chunk id so results are stable. The top 10 are returned.

## Why

Dense search finds paraphrases. Keyword search finds exact names, codes and numbers that a small embedding model blurs. RRF uses ranks only, so the two score scales never need to be compared. The OR query matters because a natural question like "what is the refund deadline" has words that no single chunk contains together.

Every query filters on tenant_id in SQL, so one tenant can never see another tenant's chunks. Tests check this for all three search functions.

## Options considered

- Real BM25 in Python. True BM25, but it needs an in-memory index per tenant that must be rebuilt after each upload.
- AND queries (`plainto_tsquery`). One SQL call, but natural questions often match nothing.
- Weighted score sums instead of ranks. Needs normalization of two unrelated scales.

## Downside

`ts_rank_cd` is not BM25. It has no document length normalization like BM25 and no tunable k1 or b, so the project calls it keyword search. The OR query lets common words pull in weak matches, which the reranker on Day 5 has to filter out. The HNSW index returns about 40 candidates before the tenant filter is applied, so a small tenant in a large shared table can get fewer than 50 dense hits. The weights 0.6 and 0.4 and the pool size 50 are starting values and are not tuned yet. The Day 5 eval will test them.
