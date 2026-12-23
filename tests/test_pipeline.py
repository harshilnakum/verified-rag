import json

import pytest

from fakes import FakeSearch, ScriptedLlm, verdict_json
from verified_rag.llm import LlmError
from verified_rag.pipeline import (
    NEW_CHUNK_SLOTS,
    REFUSAL_TEXT,
    STATUS_ANSWERED,
    STATUS_PARTIAL,
    STATUS_REFUSED_NO_EVIDENCE,
    STATUS_REFUSED_UNVERIFIED,
    UNVERIFIED_TEXT,
    PipelineError,
    answer_question,
    merge_hits,
)
from verified_rag.search import Hit
from verified_rag.trace import TraceRecorder
from verified_rag.verify import (
    LABEL_ERROR,
    LABEL_SUPPORTED,
    ClaimCheck,
)

QUESTION = "How long are refunds?"
PLAN = json.dumps({"kind": "SIMPLE", "sub_queries": ["refund window"]})


def make_hit(chunk_id, content="text"):
    return Hit(
        chunk_id=chunk_id,
        doc_id=1,
        filename=chunk_id + ".md",
        section_path="Refunds",
        page_number=None,
        is_table=False,
        content=content,
    )


class CountingLlm(ScriptedLlm):
    def __init__(self, replies):
        super().__init__(replies)
        self.requests = 0

    def complete(self, messages, temperature=0.0, max_tokens=1024):
        self.requests += 1
        return super().complete(messages, temperature, max_tokens)

    def complete_json(self, messages, model_class, retries=1, max_tokens=1024):
        self.requests += 1
        return super().complete_json(messages, model_class, retries, max_tokens)


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


AAA = make_hit("aaa", "Pro refunds last 30 days.")
BBB = make_hit("bbb", "Free refunds last 7 days.")
CCC = make_hit("ccc", "Refunds need a receipt.")
TWO_CLAIMS = "Pro refunds last 30 days. [aaa] Free refunds last 7 days. [bbb]"


def run(replies, table=None, default=None, **options):
    llm = CountingLlm(replies)
    search = FakeSearch(table or {}, default)
    recorder = TraceRecorder()
    result = answer_question(llm, search, QUESTION, recorder, **options)
    return result, recorder, llm, search


def step_names(recorder):
    names = []
    for entry in recorder.steps:
        names.append(entry["step"])
    return names


def test_a_fully_supported_draft_is_answered():
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json()]
    result, recorder, llm, _ = run(replies, {QUESTION: [AAA, BBB]})
    assert result.status == STATUS_ANSWERED
    assert (
        result.answer
        == "Pro refunds last 30 days. [aaa] Free refunds last 7 days. [bbb]"
    )
    assert result.retries == 0
    assert len(result.claims) == 2
    assert result.removed == []
    assert [c["chunk_id"] for c in result.citations] == ["aaa", "bbb"]
    assert result.citations[0]["filename"] == "aaa.md"
    assert result.llm_requests == 4
    assert step_names(recorder) == [
        "plan",
        "evidence",
        "draft",
        "claims",
        "verify",
        "final",
    ]


def test_no_evidence_refuses_after_one_model_call():
    result, recorder, llm, _ = run([PLAN], {})
    assert result.status == STATUS_REFUSED_NO_EVIDENCE
    assert result.answer == REFUSAL_TEXT
    assert result.llm_requests == 1
    assert step_names(recorder) == ["plan", "evidence", "final"]


def test_a_failed_claim_triggers_one_retry_that_can_fix_it():
    first = "Pro refunds last 30 days. [aaa] Refunds need a receipt. [aaa]"
    second = "Pro refunds last 30 days. [aaa] Refunds need a receipt. [ccc]"
    replies = [
        PLAN,
        first,
        verdict_json("SUPPORTED"),
        verdict_json("UNSUPPORTED"),
        second,
        verdict_json("SUPPORTED"),
        verdict_json("SUPPORTED"),
    ]
    table = {
        QUESTION: [AAA],
        "Refunds need a receipt.": [AAA, CCC],
    }
    result, recorder, llm, search = run(replies, table)
    assert result.status == STATUS_ANSWERED
    assert result.retries == 1
    assert search.queries == [QUESTION, "Refunds need a receipt."]
    again = [e for e in recorder.steps if e["step"] == "re_retrieve"][0]
    assert again["added_ids"] == ["ccc"]
    assert 'id="ccc"' in llm.calls[4][1]["content"]
    assert "[ccc]" in result.answer


def test_a_retry_with_no_new_chunks_skips_the_second_draft():
    replies = [
        PLAN,
        TWO_CLAIMS,
        verdict_json("SUPPORTED"),
        verdict_json("CONTRADICTED"),
    ]
    table = {QUESTION: [AAA, BBB], "Free refunds last 7 days.": [AAA, BBB]}
    result, recorder, llm, _ = run(replies, table)
    assert result.status == STATUS_PARTIAL
    assert result.retries == 1
    assert len(llm.calls) == 4
    assert len(result.claims) == 1
    assert result.removed[0].label == "CONTRADICTED"
    assert "Free refunds" not in result.answer


def test_only_one_retry_round_is_run():
    first = "Pro refunds last 30 days. [aaa] Odd claim. [aaa]"
    replies = [
        PLAN,
        first,
        verdict_json("SUPPORTED"),
        verdict_json("UNSUPPORTED"),
        first,
        verdict_json("SUPPORTED"),
        verdict_json("UNSUPPORTED"),
    ]
    table = {QUESTION: [AAA], "Odd claim.": [AAA, CCC]}
    result, recorder, llm, search = run(replies, table)
    assert result.status == STATUS_PARTIAL
    assert result.retries == 1
    assert search.queries.count("Odd claim.") == 1
    assert step_names(recorder).count("draft") == 2


def test_zero_retries_never_searches_again():
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json("UNSUPPORTED")]
    result, _, _, search = run(replies, {QUESTION: [AAA, BBB]}, max_retries=0)
    assert result.status == STATUS_PARTIAL
    assert result.retries == 0
    assert search.queries == [QUESTION]


def test_when_nothing_is_supported_the_answer_is_refused():
    replies = [
        PLAN,
        TWO_CLAIMS,
        verdict_json("UNSUPPORTED"),
        verdict_json("UNSUPPORTED"),
    ]
    result, _, _, _ = run(replies, {QUESTION: [AAA, BBB]})
    assert result.status == STATUS_REFUSED_UNVERIFIED
    assert result.answer == UNVERIFIED_TEXT
    assert result.claims == []
    assert result.citations == []
    assert len(result.removed) == 2


def test_verifier_outages_do_not_cause_a_retry():
    outage = LlmError("both providers down")
    replies = [PLAN, TWO_CLAIMS, outage, outage]
    result, recorder, _, search = run(replies, {QUESTION: [AAA, BBB]})
    assert result.status == STATUS_REFUSED_UNVERIFIED
    assert result.retries == 0
    assert search.queries == [QUESTION]
    assert result.removed[0].label == LABEL_ERROR


def test_a_draft_failure_raises_and_leaves_a_trace():
    replies = [PLAN, LlmError("providers down")]
    llm = CountingLlm(replies)
    recorder = TraceRecorder()
    search = FakeSearch({QUESTION: [AAA]})
    with pytest.raises(PipelineError):
        answer_question(llm, search, QUESTION, recorder)
    last = recorder.steps[-1]
    assert last["step"] == "error"
    assert last["where"] == "draft"


def test_an_uncited_but_supported_claim_is_kept_without_a_tag():
    draft = "Pro refunds last 30 days. [aaa] The documents do not mention gold plans."
    replies = [PLAN, draft, verdict_json(), verdict_json()]
    result, _, llm, _ = run(replies, {QUESTION: [AAA, BBB]})
    assert result.status == STATUS_ANSWERED
    assert result.answer.endswith("The documents do not mention gold plans.")
    assert 'id="bbb"' in llm.calls[3][1]["content"]


def test_a_draft_with_no_sentences_is_refused():
    replies = [PLAN, "   \n  "]
    with pytest.raises(PipelineError):
        run(replies, {QUESTION: [AAA]})


def test_a_draft_with_only_invented_ids_is_checked_against_all_evidence():
    replies = [PLAN, "Refunds last forever. [zzz]", verdict_json("UNSUPPORTED")]
    result, _, _, _ = run(replies, {QUESTION: [AAA]}, max_retries=0)
    assert result.status == STATUS_REFUSED_UNVERIFIED


def test_the_trace_records_every_verdict_and_the_draft_text():
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json("UNSUPPORTED", "no")]
    _, recorder, _, _ = run(replies, {QUESTION: [AAA, BBB]}, max_retries=0)
    verify = [e for e in recorder.steps if e["step"] == "verify"][0]
    assert verify["checks"][1]["label"] == "UNSUPPORTED"
    assert verify["checks"][1]["reason"] == "no"
    draft = [e for e in recorder.steps if e["step"] == "draft"][0]
    assert draft["text"] == TWO_CLAIMS
    json.dumps(recorder.steps)


def test_the_trace_clock_is_used_for_step_times():
    llm = CountingLlm([PLAN])
    recorder = TraceRecorder(StepClock())
    answer_question(llm, FakeSearch({}), QUESTION, recorder)
    times = []
    for entry in recorder.steps:
        times.append(entry["ms"])
    assert times == sorted(times)
    assert times[0] > 0


def make_check(label, ids):
    return ClaimCheck(None, label, "", "cited", ids)


def test_merge_keeps_supported_chunks_and_makes_room_for_new_ones():
    old = []
    for i in range(8):
        old.append(make_hit("o" + str(i)))
    fresh = [make_hit("n1"), make_hit("n2"), make_hit("n3")]
    checks = [
        make_check(LABEL_SUPPORTED, ["o0", "o1"]),
        make_check("UNSUPPORTED", ["o2"]),
    ]
    merged = merge_hits(old, fresh, checks, 8)
    ids = []
    for hit in merged:
        ids.append(hit.chunk_id)
    assert len(ids) == 8
    assert "o0" in ids and "o1" in ids
    assert ids.count("n1") == 1 and "n3" in ids
    assert len(set(ids)) == 8


def test_merge_never_exceeds_the_cap_or_repeats():
    old = [make_hit("a"), make_hit("b")]
    merged = merge_hits(old, [make_hit("c")], [make_check(LABEL_SUPPORTED, ["a"])], 8)
    ids = []
    for hit in merged:
        ids.append(hit.chunk_id)
    assert sorted(ids) == ["a", "b", "c"]
    assert NEW_CHUNK_SLOTS == 3


def test_merge_makes_room_even_when_every_old_chunk_was_supported():
    old = []
    ids = []
    for i in range(8):
        old.append(make_hit("o" + str(i)))
        ids.append("o" + str(i))
    fresh = [make_hit("n1"), make_hit("n2")]
    merged = merge_hits(old, fresh, [make_check(LABEL_SUPPORTED, ids)], 8)
    got = []
    for hit in merged:
        got.append(hit.chunk_id)
    assert len(got) == 8
    assert "n1" in got and "n2" in got


def test_a_retry_adds_at_most_three_new_chunks():
    extra = []
    for i in range(6):
        extra.append(make_hit("n" + str(i)))
    replies = [
        PLAN,
        "One. [aaa]",
        verdict_json("UNSUPPORTED"),
        "One. [aaa]",
        verdict_json("UNSUPPORTED"),
    ]
    table = {QUESTION: [AAA], "One.": extra}
    _, recorder, _, _ = run(replies, table)
    again = [e for e in recorder.steps if e["step"] == "re_retrieve"][0]
    assert again["added_ids"] == ["n0", "n1", "n2"]


def test_a_retry_searches_for_at_most_four_failed_claims():
    draft = "A one. [aaa] B two. [aaa] C three. [aaa] D four. [aaa] E five. [aaa]"
    bad = verdict_json("UNSUPPORTED")
    replies = [PLAN, draft, bad, bad, bad, bad, bad]
    _, recorder, _, search = run(replies, {QUESTION: [AAA]})
    again = [e for e in recorder.steps if e["step"] == "re_retrieve"][0]
    assert len(again["queries"]) == 4
    assert len(search.queries) == 5


def test_one_chunk_cited_twice_is_listed_once():
    draft = "One fact. [aaa] Second fact. [aaa]"
    replies = [PLAN, draft, verdict_json(), verdict_json()]
    result, _, _, _ = run(replies, {QUESTION: [AAA]})
    assert len(result.citations) == 1
