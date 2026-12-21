import json

import pytest

from fakes import ScriptedLlm
from verified_rag.decompose import (
    KIND_MULTI_HOP,
    KIND_SIMPLE,
    MAX_QUERY_CHARS,
    clean_queries,
    decompose,
)
from verified_rag.llm import LlmError


def reply(kind, queries):
    return json.dumps({"kind": kind, "sub_queries": queries})


def test_simple_question_keeps_the_original_text():
    llm = ScriptedLlm([reply("SIMPLE", ["rephrased by the model"])])
    result = decompose(llm, "What is the refund window?")
    assert result.kind == KIND_SIMPLE
    assert result.sub_queries == ["What is the refund window?"]
    assert result.failed is False


def test_multi_hop_uses_the_model_queries():
    queries = ["refund window for Pro", "refund window for Free"]
    llm = ScriptedLlm([reply("MULTI_HOP", queries)])
    result = decompose(llm, "Which plan has the longer refund window?")
    assert result.kind == KIND_MULTI_HOP
    assert result.sub_queries == queries


def test_multi_hop_with_one_query_becomes_simple():
    llm = ScriptedLlm([reply("MULTI_HOP", ["only one"])])
    result = decompose(llm, "Original question?")
    assert result.kind == KIND_SIMPLE
    assert result.sub_queries == ["Original question?"]


def test_multi_hop_with_duplicates_becomes_simple():
    llm = ScriptedLlm([reply("MULTI_HOP", ["Same", "same ", "SAME"])])
    result = decompose(llm, "Original question?")
    assert result.kind == KIND_SIMPLE


def test_more_than_four_queries_are_cut():
    queries = ["q1", "q2", "q3", "q4", "q5", "q6"]
    llm = ScriptedLlm([reply("MULTI_HOP", queries)])
    result = decompose(llm, "Big question?")
    assert result.sub_queries == ["q1", "q2", "q3", "q4"]


def test_failure_falls_back_to_the_question():
    llm = ScriptedLlm([LlmError("both providers failed")])
    result = decompose(llm, "What is the refund window?")
    assert result.kind == KIND_SIMPLE
    assert result.sub_queries == ["What is the refund window?"]
    assert result.failed is True
    assert "both providers failed" in result.error


def test_invalid_json_falls_back_to_the_question():
    llm = ScriptedLlm(["this is not json"])
    result = decompose(llm, "Q?")
    assert result.failed is True
    assert result.sub_queries == ["Q?"]


def test_unknown_kind_falls_back_to_the_question():
    llm = ScriptedLlm([reply("COMPLEX", ["a", "b"])])
    result = decompose(llm, "Q?")
    assert result.failed is True


def test_empty_question_is_rejected_without_a_call():
    llm = ScriptedLlm([])
    with pytest.raises(ValueError):
        decompose(llm, "   ")
    assert llm.calls == []


def test_prompt_carries_the_question_as_the_user_message():
    llm = ScriptedLlm([reply("SIMPLE", ["x"])])
    decompose(llm, "  What is X?  ")
    messages = llm.calls[0]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "What is X?"}


def test_clean_queries_trims_blanks_and_long_text():
    cleaned = clean_queries(["  a   b  ", "", "   ", "x" * 1000])
    assert cleaned[0] == "a b"
    assert len(cleaned) == 2
    assert len(cleaned[1]) == MAX_QUERY_CHARS
