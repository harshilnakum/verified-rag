import math
import os

import pytest

from fakes import FakeCrossEncoder, FixedReranker
from verified_rag.rerank import (
    Reranker,
    hit_text,
    rerank_hits,
    sigmoid,
)
from verified_rag.search import Hit


def make_hit(chunk_id, content="text", path=""):
    return Hit(
        chunk_id=chunk_id,
        doc_id=1,
        filename="a.md",
        section_path=path,
        page_number=None,
        is_table=False,
        content=content,
    )


def test_sigmoid_of_zero_is_one_half():
    assert sigmoid(0.0) == 0.5


def test_sigmoid_is_symmetric():
    assert sigmoid(2.0) + sigmoid(-2.0) == pytest.approx(1.0)


def test_sigmoid_handles_huge_values_without_overflow():
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0


def test_sigmoid_matches_the_formula():
    assert sigmoid(1.5) == pytest.approx(1 / (1 + math.exp(-1.5)))


def test_reranker_turns_logits_into_probabilities():
    model = FakeCrossEncoder([0.0, 2.0, -2.0])
    scores = Reranker(model).score("q", ["a", "b", "c"])
    assert scores[0] == 0.5
    assert scores[1] == pytest.approx(0.8808, abs=1e-4)
    assert scores[2] == pytest.approx(0.1192, abs=1e-4)


def test_reranker_passes_query_texts_and_batch_size():
    model = FakeCrossEncoder([0.0, 0.0])
    Reranker(model, batch_size=7).score("question", ["a", "b"])
    assert model.calls == [("question", ["a", "b"], 7)]


def test_reranker_with_no_texts_never_loads_the_model():
    reranker = Reranker()
    assert reranker.score("q", []) == []
    assert reranker.model is None


def test_hit_text_adds_the_section_path():
    hit = make_hit("a", "body", "Policy > Refunds")
    assert hit_text(hit) == "Policy > Refunds\n\nbody"


def test_hit_text_without_a_path_is_the_content():
    assert hit_text(make_hit("a", "body")) == "body"


def test_rerank_hits_sorts_best_first_and_sets_scores():
    hits = [make_hit("a"), make_hit("b"), make_hit("c")]
    ordered = rerank_hits(FixedReranker([0.1, 0.9, 0.5]), "q", hits)
    ids = []
    for hit in ordered:
        ids.append(hit.chunk_id)
    assert ids == ["b", "c", "a"]
    assert ordered[0].rerank_score == 0.9


def test_rerank_hits_breaks_ties_by_chunk_id():
    hits = [make_hit("z"), make_hit("a")]
    ordered = rerank_hits(FixedReranker([0.5, 0.5]), "q", hits)
    assert ordered[0].chunk_id == "a"


def test_rerank_hits_with_nothing_returns_empty():
    assert rerank_hits(FixedReranker([]), "q", []) == []


def test_rerank_hits_rejects_a_wrong_number_of_scores():
    class Broken:
        def score(self, query, texts):
            return [0.5]

    hits = [make_hit("a"), make_hit("b")]
    with pytest.raises(ValueError):
        rerank_hits(Broken(), "q", hits)


needs_model = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") is None,
    reason="RUN_MODEL_TESTS is not set",
)

QUESTION = "How many days do I have to ask for a refund?"
RELEVANT = "A customer can ask for a refund within 30 days of purchase."
UNRELATED = "The office kitchen is cleaned every Friday afternoon."


@needs_model
def test_real_reranker_scores_the_relevant_passage_higher():
    scores = Reranker().score(QUESTION, [RELEVANT, UNRELATED])
    assert scores[0] > scores[1]
    assert 0.0 <= scores[1] <= scores[0] <= 1.0


@needs_model
def test_real_reranker_keeps_the_relevant_passage_above_the_threshold():
    scores = Reranker().score(QUESTION, [RELEVANT])
    assert scores[0] >= 0.20


@needs_model
def test_real_reranker_puts_an_unrelated_passage_below_the_threshold():
    scores = Reranker().score(QUESTION, [UNRELATED])
    assert scores[0] < 0.20
