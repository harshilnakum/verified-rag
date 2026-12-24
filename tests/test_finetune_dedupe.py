from finetune.dedupe import dedupe, exact_key
from finetune.example import Example, Passage

PASSAGE = Passage("a_c01", "a.md", "A", "text")


def make(number, label, claim):
    return Example("e-" + str(number), "synthetic", "g", label, claim, "r", [PASSAGE])


def test_exact_copies_are_dropped_ignoring_case_and_punctuation():
    items = [
        make(1, "SUPPORTED", "Refunds last 30 days."),
        make(2, "SUPPORTED", "refunds last 30 DAYS"),
    ]
    kept, report = dedupe(items)
    assert [e.example_id for e in kept] == ["e-1"]
    assert report.exact_dropped == 1
    assert report.near_dropped == 0
    assert report.dropped_ids == ["e-2"]


def test_the_same_claim_with_another_label_is_kept():
    items = [
        make(1, "SUPPORTED", "Refunds last 30 days."),
        make(2, "CONTRADICTED", "Refunds last 30 days."),
    ]
    kept, report = dedupe(items)
    assert len(kept) == 2
    assert exact_key(items[0]) != exact_key(items[1])


def test_near_copies_of_a_long_claim_are_dropped():
    base = (
        "The enterprise plan includes a signed order form with custom "
        "terms for each buyer and a named contact"
    )
    items = [
        make(1, "SUPPORTED", base + " today."),
        make(2, "SUPPORTED", base + " now."),
    ]
    kept, report = dedupe(items)
    assert len(kept) == 1
    assert report.near_dropped == 1


def test_different_claims_are_kept():
    items = [
        make(1, "SUPPORTED", "Refunds last 30 days from the date of purchase."),
        make(2, "SUPPORTED", "Uploads can be at most 500 megabytes in size."),
    ]
    kept, report = dedupe(items)
    assert len(kept) == 2
    assert report.kept == 2


def test_a_one_word_change_in_a_short_claim_is_not_a_near_copy():
    items = [
        make(1, "SUPPORTED", "Refunds last 30 days."),
        make(2, "SUPPORTED", "Refunds last 31 days."),
    ]
    kept, _ = dedupe(items)
    assert len(kept) == 2


def test_the_first_copy_wins_and_order_is_kept():
    items = [
        make(3, "SUPPORTED", "Alpha is first here."),
        make(1, "SUPPORTED", "Beta is second here."),
        make(2, "SUPPORTED", "alpha is first here"),
    ]
    kept, _ = dedupe(items)
    assert [e.example_id for e in kept] == ["e-3", "e-1"]


def test_empty_input():
    kept, report = dedupe([])
    assert kept == []
    assert report.kept == 0


def test_similar_but_different_claims_are_both_kept():
    items = [
        make(
            1,
            "SUPPORTED",
            "The pro plan includes two hundred gigabytes of storage today",
        ),
        make(
            2, "SUPPORTED", "The pro plan includes two hundred gigabytes for every user"
        ),
    ]
    kept, report = dedupe(items)
    assert len(kept) == 2
    assert report.near_dropped == 0
