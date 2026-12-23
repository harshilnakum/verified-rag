from dataclasses import dataclass, field

from verified_rag.claims import extract_claims
from verified_rag.decompose import decompose
from verified_rag.draft import draft_answer
from verified_rag.evidence import DEFAULT_MAX_CHUNKS, gather_evidence
from verified_rag.llm import LlmError
from verified_rag.retrieve import STATUS_OK, STATUS_REFUSED
from verified_rag.verify import (
    LABEL_ERROR,
    LABEL_SUPPORTED,
    failed_checks,
    verify_claims,
)

STATUS_ANSWERED = "ANSWERED"
STATUS_PARTIAL = "PARTIAL"
STATUS_REFUSED_NO_EVIDENCE = STATUS_REFUSED
STATUS_REFUSED_UNVERIFIED = "REFUSED_UNVERIFIED"
REFUSAL_TEXT = "The documents do not contain enough information to answer this."
UNVERIFIED_TEXT = "I could not verify an answer from the documents."
MAX_RETRY_ROUNDS = 1
MAX_RETRY_QUERIES = 4
NEW_CHUNK_SLOTS = 3
MAX_TRACE_TEXT = 4000


class PipelineError(RuntimeError):
    pass


@dataclass
class FinalClaim:
    text: str
    chunk_ids: list
    label: str
    reason: str
    scope: str


@dataclass
class QueryResult:
    status: str
    answer: str
    claims: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    retries: int = 0
    llm_requests: int = 0


def answer_question(
    client,
    search_one,
    question,
    recorder,
    max_retries=MAX_RETRY_ROUNDS,
    max_chunks=DEFAULT_MAX_CHUNKS,
):
    requests_before = count_requests(client)
    plan = decompose(client, question)
    recorder.add(
        "plan",
        kind=plan.kind,
        sub_queries=plan.sub_queries,
        failed=plan.failed,
        error=plan.error,
    )
    evidence = gather_evidence(search_one, plan.sub_queries, max_chunks)
    recorder.add(
        "evidence",
        status=evidence.status,
        chunk_ids=ids_of(evidence.hits),
        unanswered=evidence.unanswered,
    )
    if evidence.status != STATUS_OK:
        result = QueryResult(STATUS_REFUSED_NO_EVIDENCE, REFUSAL_TEXT)
        recorder.add("final", status=result.status, kept=0, removed=0, retries=0)
        return close_result(result, client, requests_before)
    hits = evidence.hits
    checks = draft_and_verify(client, recorder, question, hits, evidence.unanswered, 0)
    retries = 0
    while len(retryable_checks(checks)) > 0 and retries < max_retries:
        retries += 1
        fresh = re_retrieve(search_one, recorder, checks, hits)
        if len(fresh) == 0:
            break
        hits = merge_hits(hits, fresh, checks, max_chunks)
        checks = draft_and_verify(
            client, recorder, question, hits, evidence.unanswered, retries
        )
    result = finalize(checks, hits)
    result.retries = retries
    recorder.add(
        "final",
        status=result.status,
        kept=len(result.claims),
        removed=len(result.removed),
        retries=retries,
    )
    return close_result(result, client, requests_before)


def draft_and_verify(client, recorder, question, hits, unanswered, round_number):
    try:
        draft = draft_answer(client, question, hits, unanswered)
    except LlmError as error:
        recorder.add("error", where="draft", message=str(error)[:300])
        raise PipelineError("the draft could not be written") from error
    recorder.add(
        "draft",
        round=round_number,
        text=draft.text[:MAX_TRACE_TEXT],
        model=draft.model,
        fallback_used=draft.fallback_used,
    )
    claims = extract_claims(draft.text, ids_of(hits))
    items = []
    for claim in claims:
        items.append(
            {
                "index": claim.index,
                "text": claim.text,
                "chunk_ids": claim.chunk_ids,
                "reason": claim.reason,
            }
        )
    recorder.add("claims", round=round_number, items=items)
    checks = verify_claims(client, claims, hits)
    results = []
    for check in checks:
        results.append(
            {
                "index": check.claim.index,
                "label": check.label,
                "scope": check.scope,
                "chunk_ids": check.chunk_ids,
                "reason": check.reason,
            }
        )
    recorder.add("verify", round=round_number, checks=results)
    return checks


def re_retrieve(search_one, recorder, checks, hits):
    known = set(ids_of(hits))
    queries = []
    for check in retryable_checks(checks):
        if len(queries) < MAX_RETRY_QUERIES:
            queries.append(check.claim.text)
    fresh = []
    for query in queries:
        retrieval = search_one(query)
        if retrieval.status != STATUS_OK:
            continue
        for hit in retrieval.hits:
            if hit.chunk_id in known:
                continue
            known.add(hit.chunk_id)
            fresh.append(hit)
    fresh = fresh[:NEW_CHUNK_SLOTS]
    recorder.add("re_retrieve", queries=queries, added_ids=ids_of(fresh))
    return fresh


def merge_hits(old_hits, fresh, checks, max_chunks):
    supported_ids = set()
    for check in checks:
        if check.label == LABEL_SUPPORTED:
            supported_ids.update(check.chunk_ids)
    merged = []
    room = max_chunks - len(fresh)
    for hit in old_hits:
        if hit.chunk_id in supported_ids and len(merged) < room:
            merged.append(hit)
    merged.extend(fresh)
    taken = set(ids_of(merged))
    for hit in old_hits:
        if len(merged) >= max_chunks:
            break
        if hit.chunk_id not in taken:
            merged.append(hit)
    return merged


def retryable_checks(checks):
    retryable = []
    for check in failed_checks(checks):
        if check.label != LABEL_ERROR:
            retryable.append(check)
    return retryable


def finalize(checks, hits):
    kept = []
    removed = []
    for check in checks:
        final = FinalClaim(
            text=check.claim.text,
            chunk_ids=list(check.claim.chunk_ids),
            label=check.label,
            reason=check.reason,
            scope=check.scope,
        )
        if check.label == LABEL_SUPPORTED:
            kept.append(final)
        else:
            removed.append(final)
    if len(kept) == 0:
        return QueryResult(STATUS_REFUSED_UNVERIFIED, UNVERIFIED_TEXT, [], removed, [])
    status = STATUS_ANSWERED
    if len(removed) > 0:
        status = STATUS_PARTIAL
    return QueryResult(
        status, write_answer(kept), kept, removed, build_citations(kept, hits)
    )


def write_answer(kept):
    sentences = []
    for claim in kept:
        text = claim.text
        if len(claim.chunk_ids) > 0:
            text = text + " [" + ", ".join(claim.chunk_ids) + "]"
        sentences.append(text)
    return " ".join(sentences)


def build_citations(kept, hits):
    by_id = {}
    for hit in hits:
        by_id[hit.chunk_id] = hit
    citations = []
    seen = set()
    for claim in kept:
        for chunk_id in claim.chunk_ids:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            hit = by_id[chunk_id]
            citations.append(
                {
                    "chunk_id": chunk_id,
                    "filename": hit.filename,
                    "section_path": hit.section_path,
                    "page_number": hit.page_number,
                }
            )
    return citations


def close_result(result, client, requests_before):
    result.llm_requests = count_requests(client) - requests_before
    return result


def count_requests(client):
    return getattr(client, "requests", 0)


def ids_of(hits):
    ids = []
    for hit in hits:
        ids.append(hit.chunk_id)
    return ids
