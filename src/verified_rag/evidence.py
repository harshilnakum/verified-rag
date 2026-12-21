from dataclasses import dataclass

from verified_rag.retrieve import STATUS_OK, STATUS_REFUSED

DEFAULT_MAX_CHUNKS = 8


@dataclass
class EvidenceSet:
    status: str
    hits: list
    unanswered: list


def gather_evidence(search_one, sub_queries, max_chunks=DEFAULT_MAX_CHUNKS):
    lists = []
    unanswered = []
    for query in sub_queries:
        retrieval = search_one(query)
        if retrieval.status == STATUS_OK:
            lists.append(retrieval.hits)
        else:
            unanswered.append(query)
    if len(lists) == 0:
        return EvidenceSet(STATUS_REFUSED, [], unanswered)
    hits = round_robin(lists, max_chunks)
    return EvidenceSet(STATUS_OK, hits, unanswered)


def round_robin(lists, max_chunks):
    best = best_scores(lists)
    chosen = []
    taken = set()
    position = 0
    longest = 0
    for hits in lists:
        longest = max(longest, len(hits))
    while position < longest and len(chosen) < max_chunks:
        for hits in lists:
            if position >= len(hits) or len(chosen) == max_chunks:
                continue
            hit = hits[position]
            if hit.chunk_id in taken:
                continue
            taken.add(hit.chunk_id)
            hit.rerank_score = best[hit.chunk_id]
            chosen.append(hit)
        position += 1
    return chosen


def best_scores(lists):
    best = {}
    for hits in lists:
        for hit in hits:
            old = best.get(hit.chunk_id, 0.0)
            best[hit.chunk_id] = max(old, hit.rerank_score)
    return best
