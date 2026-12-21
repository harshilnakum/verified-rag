from dataclasses import dataclass

from verified_rag.rerank import rerank_hits
from verified_rag.search import DEFAULT_LIMIT, search

DEFAULT_CANDIDATES = 20
DEFAULT_KEEP = 6
DEFAULT_MIN_SCORE = 0.20
STATUS_OK = "OK"
STATUS_REFUSED = "REFUSED_NO_EVIDENCE"


@dataclass
class Retrieval:
    status: str
    hits: list
    best_score: float
    candidates: int


def retrieve(
    conn,
    embedder,
    reranker,
    tenant_id,
    query,
    limit=DEFAULT_LIMIT,
    candidates=DEFAULT_CANDIDATES,
    keep=DEFAULT_KEEP,
    min_score=DEFAULT_MIN_SCORE,
):
    fused = search(conn, embedder, tenant_id, query, limit, candidates)
    return select_evidence(reranker, query, fused, keep, min_score)


def select_evidence(
    reranker,
    query,
    fused,
    keep=DEFAULT_KEEP,
    min_score=DEFAULT_MIN_SCORE,
):
    if len(fused) == 0:
        return Retrieval(STATUS_REFUSED, [], 0.0, 0)
    ranked = rerank_hits(reranker, query, fused)
    kept = []
    for hit in ranked:
        if len(kept) == keep:
            break
        if hit.rerank_score >= min_score:
            kept.append(hit)
    status = STATUS_OK
    if len(kept) == 0:
        status = STATUS_REFUSED
    return Retrieval(status, kept, ranked[0].rerank_score, len(fused))
