# 0011: Claim verifier, one retry and the /query endpoint

## Decision

Every claim in a draft is checked on its own. One model call gets the claim and only the chunks it cites, and returns JSON with a label (`SUPPORTED`, `UNSUPPORTED` or `CONTRADICTED`) and a short reason. The reply is validated with Pydantic and retried once, like the other JSON calls. If the call still fails, the claim is marked `ERROR` and counts as not supported, so an outage never lets a claim through. A claim with no valid citation is checked against all the evidence instead, so a sentence cannot skip the check by leaving out its tag. At most 12 claims are checked per draft, and the rest are marked unsupported without a call.

If any claim is `UNSUPPORTED` or `CONTRADICTED`, the pipeline retries once. Each failed claim (at most 4) is used as a new search query. Up to 3 new chunks are added, the old chunks that supported a claim are kept, the total stays at 8 or less, the draft is written again from the new evidence, and every claim is checked again. If the search finds nothing new, there is no second draft. A failure caused only by verifier errors does not start a retry. After the retry, claims that still fail are removed from the answer. The answer is then built from the supported claims, each followed by its chunk tags.

The status is `ANSWERED` (nothing removed), `PARTIAL` (some removed), `REFUSED_UNVERIFIED` (nothing left) or `REFUSED_NO_EVIDENCE` (retrieval found nothing). A draft that cannot be written at all returns HTTP 502.

`POST /query` takes a question (1 to 1,000 characters) and the `X-Tenant-ID` header, and returns the status, the answer, the kept claims, the citations, the number of removed claims, the retry count, the number of provider requests and a `trace_id`. The removed sentences are not returned. They are in the trace.

Every call writes one row to `query_traces`: tenant, question, status, answer, a JSON list of steps (plan, evidence, draft text, claims, every verdict, re-retrieval, final), counts and the time. `GET /traces/{id}` returns a row only for the tenant that made it.

## Why

Checking a claim against only its own chunks keeps the question small and the label clear, and it is the same input and output shape a small fine-tuned verifier will have, so the API verifier can later label training data and be compared with the small model. Failing closed is the safe default for a system whose point is to avoid unsupported answers. One retry bounds the cost, since the worst case is about 30 provider calls. Returning only supported text means the user never sees a sentence the system could not verify. Postgres traces can be queried for the error analysis.

## Options considered

- One call for the whole draft: cheaper, but the labels are less isolated and it does not match the small model.
- No retry, drop failed claims: cheapest, but a badly retrieved fact is lost even when the documents have it.
- Trace file on disk: no schema change, but harder to query and unsafe with several workers.

## Weak spots

- Nothing has run against a real model. The verifier prompt is untested on real answers, and its quality is unmeasured until the eval run.
- An uncited claim checked against all 8 chunks can pass on a chunk the draft never named, and it is then shown without a citation.
- A multi-fact sentence is one claim, so it can pass with one fact unchecked.
- The verifier can be wrong in both directions. A false `UNSUPPORTED` removes a true sentence.
- Re-retrieval uses the claim text as the query, which can find chunks that repeat the same wrong idea.
- Verification calls run one after another, so a long answer is slow.
