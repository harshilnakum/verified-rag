import pytest

from finetune.example import to_row
from finetune.synthetic import (
    MIN_CHUNK_WORDS,
    MIN_ENTITY_COUNT,
    collect_pool,
    good_sentences,
    load_chunks,
    make_examples,
)

REFUNDS = "\n\n".join(
    [
        "# Acme Refunds",
        "## Annual plans",
        "An annual plan can be refunded in full within 30 days of purchase. "
        "After that the plan stays active until the end of the year and no "
        "money is returned.",
        "## Monthly plans",
        "Monthly plans are not refunded once the billing date has passed in "
        "Berlin. A customer who cancels keeps access until the end of the "
        "paid month.",
        "## Tiny",
        "This short note has only eight words total.",
    ]
)

LIMITS = "\n\n".join(
    [
        "# Acme Limits",
        "## Uploads",
        "A single upload can be at most 500 megabytes in size. Larger files "
        "must be split before they are sent to Madrid.",
        "## Rates",
        "The API allows 60 requests per minute for each key. Requests above "
        "that limit receive an error and must be tried again later.",
    ]
)


PLANS = "\n\n".join(
    [
        "# Acme Plans",
        "## Free",
        "The free plan includes 5 gigabytes of storage and one project for "
        "each user of the product at no cost.",
        "## Pro",
        "The pro plan includes 200 gigabytes of storage and unlimited projects "
        "for each user of the product.",
        "## Team",
        "The team plan adds shared folders and an audit log that records every "
        "change made by any member.",
        "## Business",
        "The business plan adds single sign on and a named support contact for "
        "every account in the company.",
        "## Enterprise",
        "The enterprise plan is priced by quote and includes a signed order "
        "form with custom terms for each buyer.",
    ]
)


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "plans.md").write_text(PLANS)
    (tmp_path / "refunds.md").write_text(REFUNDS)
    (tmp_path / "limits.md").write_text(LIMITS)
    (tmp_path / "notes.txt").write_text("ignored file with many words in it right here")
    return tmp_path


def passage_text(example):
    parts = []
    for passage in example.passages:
        parts.append(passage.content)
    return "\n".join(parts)


def test_only_known_document_types_are_loaded(docs):
    assert sorted(load_chunks(docs).keys()) == ["limits", "plans", "refunds"]


def test_all_three_labels_are_made(docs):
    labels = set()
    for example in make_examples(docs, 1):
        labels.add(example.label)
    assert labels == {"SUPPORTED", "CONTRADICTED", "UNSUPPORTED"}


def test_a_supported_claim_is_a_sentence_from_a_passage(docs):
    found = 0
    for example in make_examples(docs, 2):
        if example.label == "SUPPORTED":
            found += 1
            assert example.claim in passage_text(example)
    assert found > 0


def test_a_contradicted_claim_is_not_in_any_passage(docs):
    found = 0
    for example in make_examples(docs, 3):
        if example.label == "CONTRADICTED":
            found += 1
            assert example.claim not in passage_text(example)
            assert example.reason.startswith("The passage")
    assert found > 0


def test_every_example_has_its_gold_chunk_and_at_most_two_distractors(docs):
    for example in make_examples(docs, 4):
        assert 1 <= len(example.passages) <= 3
        ids = []
        for passage in example.passages:
            ids.append(passage.chunk_id)
        assert len(set(ids)) == len(ids)
        stem = example.group.split("_c")[0]
        for passage in example.passages:
            assert passage.chunk_id.startswith(stem + "_c")


def test_the_group_is_the_id_of_the_chunk_the_claim_comes_from(docs):
    checked = 0
    for example in make_examples(docs, 5):
        if example.label != "SUPPORTED":
            continue
        for passage in example.passages:
            if example.claim in passage.content:
                assert example.group == passage.chunk_id
                checked += 1
    assert checked > 0


def test_short_chunks_make_no_examples(docs):
    for example in make_examples(docs, 6):
        if example.label == "SUPPORTED":
            assert "short note" not in example.claim
    assert MIN_CHUNK_WORDS > 3


def test_ids_are_unique_and_rows_are_valid(docs):
    seen = set()
    for example in make_examples(docs, 7):
        assert example.example_id not in seen
        seen.add(example.example_id)
        assert to_row(example)["label"] == example.label


def test_the_same_seed_gives_the_same_examples_and_another_seed_differs(docs):
    first = make_examples(docs, 8)
    again = make_examples(docs, 8)
    other = make_examples(docs, 9)
    assert [e.claim for e in first] == [e.claim for e in again]
    assert [e.claim for e in first] != [e.claim for e in other]


def test_per_sentence_limits_the_labels_made_from_one_sentence(docs):
    one = make_examples(docs, 10, per_sentence=1)
    for example in one:
        assert example.label == "SUPPORTED"
    three = make_examples(docs, 10, per_sentence=3)
    assert len(three) > len(one)


def test_an_empty_folder_makes_nothing(tmp_path):
    assert make_examples(tmp_path, 1) == []


def test_a_sentence_without_an_ending_mark_is_not_a_claim_candidate():
    text = "Pods run containers on every node. The kubelet watches them closely"
    assert good_sentences(text) == ["Pods run containers on every node."]


def test_a_sentence_ending_with_a_colon_is_not_a_claim_candidate():
    text = "Init containers are exactly like regular containers, except:"
    assert good_sentences(text) == []


def test_a_question_and_an_exclamation_are_claim_candidates():
    text = (
        "Is every pod scheduled on one node today? Yes every single pod is placed now!"
    )
    assert len(good_sentences(text)) == 2


def test_an_entity_needs_enough_mentions_to_enter_the_pool():
    rare = "Pods run in a Cluster."
    common = "Pods run in a Node."
    texts = [rare] + [common] * MIN_ENTITY_COUNT
    docs = {"a": [Chunk(t) for t in texts]}
    pool = collect_pool(docs)
    assert "Node" in pool
    assert "Cluster" not in pool


class Chunk:
    def __init__(self, text):
        self.text = text
