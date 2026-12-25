import json
import random

import pytest

from finetune.example import (
    ClaimText,
    Example,
    ExampleError,
    Passage,
    claim_of_row,
    passages_of_row,
    to_messages,
    to_row,
)
from finetune.perturb import (
    add_detail,
    change_date,
    change_entity,
    change_number,
    contradict,
    entity_contexts,
    entity_pool,
    flip_negation,
    other_number,
    previous_word,
    unrelated,
    word_overlap,
)
from verified_rag.verify import SYSTEM_PROMPT, Verdict, build_prompt

PASSAGE = Passage("refunds_c01", "refunds.md", "Refunds", "Refunds last 30 days.")


def make_example(label="SUPPORTED", claim="Refunds last 30 days."):
    return Example("x-1", "synthetic", "refunds_c01", label, claim, "ok", [PASSAGE])


def test_the_prompt_is_exactly_the_one_the_verifier_uses_at_run_time():
    messages = to_messages(make_example())
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    expected = build_prompt(ClaimText("Refunds last 30 days."), [PASSAGE])
    assert messages[1] == {"role": "user", "content": expected}


def test_the_answer_is_json_the_verifier_model_accepts():
    messages = to_messages(make_example("CONTRADICTED"))
    verdict = Verdict.model_validate_json(messages[2]["content"])
    assert verdict.label == "CONTRADICTED"
    assert verdict.reason == "ok"
    assert list(json.loads(messages[2]["content"]).keys()) == ["label", "reason"]


def test_a_row_has_the_fields_the_trainer_and_the_stats_need():
    row = to_row(make_example())
    assert row["id"] == "x-1"
    assert row["source"] == "synthetic"
    assert row["group"] == "refunds_c01"
    assert row["label"] == "SUPPORTED"
    assert len(row["messages"]) == 3


def test_the_claim_and_passages_can_be_read_back_from_a_row():
    row = to_row(make_example())
    assert claim_of_row(row) == "Refunds last 30 days."
    assert "Refunds last 30 days." in passages_of_row(row)
    assert "Claim:" not in passages_of_row(row)


def test_a_claim_with_a_line_break_is_rejected():
    with pytest.raises(ExampleError):
        to_row(make_example(claim="He wrote\nClaim: x here"))


def test_a_row_without_a_claim_line_is_an_error():
    row = {"messages": [{}, {"content": "Passages only"}, {}]}
    with pytest.raises(ExampleError):
        claim_of_row(row)
    with pytest.raises(ExampleError):
        passages_of_row(row)


def test_bad_examples_are_rejected():
    with pytest.raises(ExampleError):
        to_row(make_example("MAYBE"))
    with pytest.raises(ExampleError):
        to_row(make_example(claim="  "))
    empty = make_example()
    empty.passages = []
    with pytest.raises(ExampleError):
        to_row(empty)


def test_a_changed_number_differs_and_the_reason_names_both():
    rng = random.Random(1)
    sentence = "Refunds are paid within 30 days of purchase."
    for _ in range(20):
        text, reason = change_number(sentence, rng)
        assert text != sentence
        assert "30" in reason
        assert text.startswith("Refunds are paid within ")
        assert text.endswith(" days of purchase.")


def test_number_changes_keep_decimals_and_thousands():
    rng = random.Random(2)
    text, _ = change_number("Uptime is 99.95 percent.", rng)
    new = text.split()[2]
    assert len(new.split(".")[1]) == 2
    big = other_number("1,200", rng)
    assert "," in big or int(big) < 1000


def test_number_change_needs_a_number():
    assert change_number("No digits here.", random.Random(1)) is None


def test_numbers_inside_words_are_left_alone():
    assert change_number("Use the abc123 tool.", random.Random(1)) is None


def test_other_number_never_goes_to_zero_or_negative():
    rng = random.Random(3)
    for _ in range(200):
        new = other_number("1", rng)
        assert new is None or int(new) > 0


def test_year_and_month_changes():
    rng = random.Random(4)
    seen = set()
    for _ in range(30):
        text, reason = change_date("The plan started in March 2022.", rng)
        assert text != "The plan started in March 2022."
        seen.add(("March" not in text, "2022" not in text))
    assert (True, False) in seen
    assert (False, True) in seen


def test_date_change_needs_a_date():
    assert change_date("Nothing to see.", random.Random(1)) is None


def test_entity_swap_uses_the_pool_and_skips_the_first_word():
    rng = random.Random(5)
    pool = ["Berlin", "Madrid", "Paris"]
    text, reason = change_entity("Orders ship from Berlin daily.", pool, rng)
    assert "Berlin" not in text
    assert "Berlin" in reason
    assert change_entity("Berlin ships daily.", pool, rng) is None


def test_entity_swap_does_not_reuse_a_name_already_in_the_sentence():
    rng = random.Random(6)
    pool = ["Berlin", "Madrid"]
    assert change_entity("Orders ship from Berlin or Madrid.", pool, rng) is None


def test_entity_pool_is_sorted_and_skips_sentence_starts():
    pool = entity_pool(["Alpha ships to Zurich and Bern.", "Then we visit Oslo."])
    assert pool == ["Bern", "Oslo", "Zurich"]


def test_negation_is_flipped():
    text, reason = flip_negation(
        "Plans are never refunded after day 5.", random.Random(1)
    )
    assert "are always refunded" in text
    assert "opposite" in reason
    assert flip_negation("Plans renew yearly.", random.Random(1)) is None


def test_added_detail_keeps_the_sentence_ending_and_adds_a_clause():
    text, reason = add_detail("Refunds last 30 days.", random.Random(1))
    assert text.startswith("Refunds last 30 days, ")
    assert text.endswith(".")
    assert "does not say" in reason


def test_added_detail_without_a_full_stop_adds_none():
    text, _ = add_detail("Refunds last 30 days", random.Random(1))
    assert not text.endswith(".")


def test_unrelated_sentence_has_little_overlap_or_none():
    pool = [
        "Servers are backed up every night at midnight by the team.",
        "Refunds last 30 days from the date of purchase here.",
    ]
    found = unrelated(
        pool, "Refunds last 30 days from the date of purchase here.", random.Random(1)
    )
    assert found[0].startswith("Servers are backed up")
    assert unrelated(pool[1:], pool[1], random.Random(1)) is None
    assert unrelated(["Too short."], "anything", random.Random(1)) is None


def test_word_overlap_of_an_empty_sentence_is_zero():
    assert word_overlap("", "abc") == 0.0
    assert word_overlap("a b", "a c") == 0.5


def test_contradict_always_changes_the_sentence_or_gives_up():
    rng = random.Random(7)
    assert contradict("Nothing to change here at all.", [], rng) is None
    for seed in range(30):
        text, reason = contradict(
            "Refunds are paid in 30 days from Berlin.", ["Paris"], random.Random(seed)
        )
        assert text != "Refunds are paid in 30 days from Berlin."
        assert reason != ""


def test_same_seed_gives_the_same_change():
    first = contradict(
        "Orders ship in 5 days from Berlin.", ["Paris"], random.Random(9)
    )
    second = contradict(
        "Orders ship in 5 days from Berlin.", ["Paris"], random.Random(9)
    )
    assert first == second


def test_entity_swap_only_changes_a_name_that_is_in_the_pool():
    rng = random.Random(4)
    assert (
        change_entity("Orders ship from Oslo daily.", ["Berlin", "Madrid"], rng) is None
    )


def test_entity_swap_skips_a_name_that_starts_a_sentence():
    rng = random.Random(4)
    sentence = "It rained all day. Berlin was dry."
    assert change_entity(sentence, ["Berlin", "Madrid"], rng) is None


def test_entity_swap_skips_a_name_after_a_colon():
    rng = random.Random(4)
    assert change_entity("Rule: Berlin ships daily.", ["Berlin", "Madrid"], rng) is None


def test_entity_pool_skips_names_after_a_period_or_a_line_break():
    texts = ["It ended. Alpha began.", "Line one\nBeta starts here and Gamma ends."]
    assert entity_pool(texts) == ["Gamma"]


def test_entity_pool_can_require_several_mentions():
    texts = ["We use Oslo and Bern.", "We use Oslo again."]
    assert entity_pool(texts, min_count=2) == ["Oslo"]
    assert entity_pool(texts) == ["Bern", "Oslo"]


def test_entity_pool_counts_every_text():
    texts = ["We use Oslo.", "We use Oslo.", "We use Oslo."]
    assert entity_pool(texts, min_count=3) == ["Oslo"]
    assert entity_pool(texts, min_count=4) == []


def test_previous_word_is_lower_case_and_empty_at_the_start():
    assert previous_word("Orders ship to Oslo", 15) == "to"
    assert previous_word("The Pod", 4) == "the"
    assert previous_word("Pod", 0) == ""


def test_entity_contexts_list_the_words_seen_before_each_name():
    texts = ["We ship to Oslo and from Oslo.", "Go to Bern."]
    contexts = entity_contexts(texts)
    assert contexts["Oslo"] == {"to", "from"}
    assert contexts["Bern"] == {"to"}


def test_entity_contexts_keep_the_mention_limit():
    texts = ["We ship to Oslo.", "We ship to Oslo and Bern."]
    assert sorted(entity_contexts(texts, min_count=2)) == ["Oslo"]


def test_entity_swap_with_contexts_only_uses_names_seen_in_that_position():
    contexts = {"Oslo": {"to"}, "Bern": {"to"}, "Madrid": {"from"}}
    for seed in range(20):
        rng = random.Random(seed)
        text, reason = change_entity("Orders ship to Oslo daily.", contexts, rng)
        assert "Bern" in text
        assert "Madrid" not in text


def test_entity_swap_with_contexts_gives_nothing_when_no_name_fits():
    contexts = {"Oslo": {"to"}, "Madrid": {"from"}}
    rng = random.Random(1)
    assert change_entity("Orders ship to Oslo daily.", contexts, rng) is None


def test_a_context_dictionary_still_refuses_names_it_does_not_know():
    contexts = {"Bern": {"to"}, "Madrid": {"to"}}
    rng = random.Random(1)
    assert change_entity("Orders ship to Oslo daily.", contexts, rng) is None
