import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from fakes import FakeSearch, ScriptedLlm, verdict_json
from test_pipeline import (
    AAA,
    BBB,
    CCC,
    PLAN,
    QUESTION,
    TWO_CLAIMS,
    CountingLlm,
)
from verified_rag.llm import LlmError
from verified_rag.pipeline import PipelineError, answer_question
from verified_rag.telemetry import (
    CONSOLE_VAR,
    ENDPOINT_VAR,
    SERVICE_NAME,
    build_provider,
)
from verified_rag.trace import TraceRecorder


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def run_traced(tracer, replies, table, question=QUESTION):
    llm = CountingLlm(replies)
    search = FakeSearch(table, None)
    recorder = TraceRecorder(tracer=tracer)
    result = answer_question(llm, search, question, recorder)
    return result, recorder


def names_of(exporter):
    names = []
    for span in exporter.get_finished_spans():
        names.append(span.name)
    return names


def find_span(exporter, name, nth=0):
    found = []
    for span in exporter.get_finished_spans():
        if span.name == name:
            found.append(span)
    return found[nth]


def test_a_simple_answer_has_one_span_per_step_under_one_root(spans):
    tracer, exporter = spans
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json()]
    run_traced(tracer, replies, {QUESTION: [AAA, BBB]})
    assert names_of(exporter) == [
        "rag.decompose",
        "rag.retrieve",
        "rag.draft",
        "rag.verify",
        "rag.query",
    ]
    root = find_span(exporter, "rag.query")
    assert root.parent is None
    for span in exporter.get_finished_spans():
        if span.name != "rag.query":
            assert span.parent.span_id == root.context.span_id


def test_the_retry_adds_re_retrieve_and_a_second_draft_and_verify(spans):
    tracer, exporter = spans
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
    table = {QUESTION: [AAA], "Refunds need a receipt.": [AAA, CCC]}
    run_traced(tracer, replies, table)
    names = names_of(exporter)
    assert names.count("rag.draft") == 2
    assert names.count("rag.verify") == 2
    assert names.count("rag.re_retrieve") == 1
    again = find_span(exporter, "rag.re_retrieve")
    assert again.attributes["queries"] == 1
    assert again.attributes["added"] == 1
    second_verify = find_span(exporter, "rag.verify", 1)
    assert second_verify.attributes["round"] == 1


def test_step_attributes_are_counts_and_labels(spans):
    tracer, exporter = spans
    replies = [PLAN, TWO_CLAIMS, verdict_json("SUPPORTED"), verdict_json("UNSUPPORTED")]
    table = {QUESTION: [AAA, BBB], "Free refunds last 7 days.": [AAA, BBB]}
    run_traced(tracer, replies, table)
    plan = find_span(exporter, "rag.decompose")
    assert plan.attributes["kind"] == "SIMPLE"
    assert plan.attributes["sub_queries"] == 1
    assert plan.attributes["failed"] is False
    got = find_span(exporter, "rag.retrieve")
    assert got.attributes["status"] == "OK"
    assert got.attributes["chunks"] == 2
    first = find_span(exporter, "rag.verify")
    assert first.attributes["claims"] == 2
    assert first.attributes["failed"] == 1
    draft = find_span(exporter, "rag.draft")
    assert draft.attributes["fallback_used"] is False


def test_the_root_span_carries_the_outcome(spans):
    tracer, exporter = spans
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json()]
    result, _ = run_traced(tracer, replies, {QUESTION: [AAA, BBB]})
    root = find_span(exporter, "rag.query")
    assert root.attributes["status"] == result.status
    assert root.attributes["kept_claims"] == 2
    assert root.attributes["removed_claims"] == 0
    assert root.attributes["retries"] == 0
    assert root.attributes["llm_requests"] == 4


def test_no_evidence_has_no_draft_span(spans):
    tracer, exporter = spans
    run_traced(tracer, [PLAN], {})
    assert names_of(exporter) == ["rag.decompose", "rag.retrieve", "rag.query"]
    root = find_span(exporter, "rag.query")
    assert root.attributes["status"] == "REFUSED_NO_EVIDENCE"


def test_spans_never_hold_the_question_or_document_text(spans):
    tracer, exporter = spans
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json()]
    run_traced(tracer, replies, {QUESTION: [AAA, BBB]})
    for span in exporter.get_finished_spans():
        dump = json.dumps(dict(span.attributes))
        assert "refund" not in dump.lower()
        assert "30 days" not in dump


def test_a_failed_draft_marks_the_draft_and_root_spans_as_errors(spans):
    tracer, exporter = spans
    llm = ScriptedLlm([PLAN, LlmError("provider down")])
    recorder = TraceRecorder(tracer=tracer)
    search = FakeSearch({QUESTION: [AAA]}, None)
    with pytest.raises(PipelineError):
        answer_question(llm, search, QUESTION, recorder)
    draft = find_span(exporter, "rag.draft")
    root = find_span(exporter, "rag.query")
    assert draft.status.status_code == StatusCode.ERROR
    assert root.status.status_code == StatusCode.ERROR


def test_the_otel_trace_id_is_saved_in_the_trace_steps(spans):
    tracer, exporter = spans
    replies = [PLAN, TWO_CLAIMS, verdict_json(), verdict_json()]
    _, recorder = run_traced(tracer, replies, {QUESTION: [AAA, BBB]})
    root = find_span(exporter, "rag.query")
    noted = []
    for entry in recorder.steps:
        if entry["step"] == "otel":
            noted.append(entry["trace_id"])
    assert noted == [format(root.context.trace_id, "032x")]


def test_without_a_tracer_provider_nothing_is_noted_and_the_answer_still_works():
    llm = CountingLlm([PLAN, TWO_CLAIMS, verdict_json(), verdict_json()])
    search = FakeSearch({QUESTION: [AAA, BBB]}, None)
    recorder = TraceRecorder()
    result = answer_question(llm, search, QUESTION, recorder)
    assert result.status == "ANSWERED"
    for entry in recorder.steps:
        assert entry["step"] != "otel"


def test_no_environment_means_no_provider():
    assert build_provider({}) is None
    assert build_provider({ENDPOINT_VAR: "", CONSOLE_VAR: "0"}) is None


def test_an_endpoint_gives_a_provider_named_for_the_service():
    provider = build_provider({ENDPOINT_VAR: "http://localhost:4318"})
    assert provider.resource.attributes["service.name"] == SERVICE_NAME
    provider.shutdown()


def test_console_flag_gives_a_provider():
    provider = build_provider({CONSOLE_VAR: "1"})
    assert provider is not None
    provider.shutdown()


def test_setup_installs_the_provider_only_when_configured(monkeypatch):
    installed = []
    monkeypatch.setattr(
        "verified_rag.telemetry.trace.set_tracer_provider", installed.append
    )
    from verified_rag.telemetry import setup_telemetry

    assert setup_telemetry({}) is None
    assert installed == []
    provider = setup_telemetry({CONSOLE_VAR: "1"})
    assert installed == [provider]
    provider.shutdown()
