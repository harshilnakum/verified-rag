import pytest

from evals.questions import Question
from finetune.example import Example, Passage
from finetune.leakage import (
    KIND_CLAIM,
    KIND_PASSAGE,
    KIND_QUESTION,
    build_eval_index,
    find_leaks,
    remove_leaks,
)

EVAL_DOC = "\n\n".join(
    [
        "# Orbit Refunds",
        "## Annual plans",
        "A customer who buys an annual plan can ask for a full refund within "
        "30 days of purchase. After that window the plan stays active until "
        "the end of the year and no refund is given.",
        "## Payment",
        "Approved refunds are sent back to the original payment method. The "
        "money usually arrives in 5 to 7 business days, depending on the bank.",
    ]
)

EVAL_CHUNK = (
    "A customer who buys an annual plan can ask for a full refund within "
    "30 days of purchase. After that window the plan stays active until "
    "the end of the year and no refund is given."
)
OTHER_CHUNK = (
    "Servers in the north region are patched every second Tuesday of the "
    "month by the platform team after a short announcement to all users."
)


@pytest.fixture
def index(tmp_path):
    (tmp_path / "orbit_refunds.md").write_text(EVAL_DOC)
    questions = [
        Question("q1", "How long do I have to ask for my money back?", "single_hop", [])
    ]
    return build_eval_index(tmp_path, questions)


def make(example_id, claim, content, label="SUPPORTED"):
    passage = Passage("x_c01", "x.md", "X", content)
    return Example(example_id, "synthetic", "g", label, claim, "r", [passage])


def kinds(leaks):
    found = []
    for leak in leaks:
        found.append(leak.kind)
    return found


def test_a_passage_copied_from_the_eval_corpus_is_a_leak(index):
    example = make(
        "e1", "Servers are patched monthly by the platform team.", EVAL_CHUNK
    )
    leaks = find_leaks(example, index)
    assert kinds(leaks) == [KIND_PASSAGE]
    assert leaks[0].eval_ref == "orbit_refunds#0"
    assert leaks[0].containment == 1.0


def test_a_passage_that_is_only_part_of_an_eval_chunk_is_a_leak(index):
    part = (
        "After that window the plan stays active until the end of the "
        "year and no refund is given."
    )
    example = make("e1", "Servers are patched monthly by the platform team.", part)
    assert kinds(find_leaks(example, index)) == [KIND_PASSAGE]


def test_an_eval_sentence_used_as_a_claim_is_a_leak(index):
    claim = "Approved refunds are sent back to the original payment method."
    example = make("e1", claim, OTHER_CHUNK)
    leaks = find_leaks(example, index)
    assert kinds(leaks) == [KIND_CLAIM]


def test_an_eval_question_used_as_a_claim_is_a_leak(index):
    claim = "How long do I have to ask for my money back?"
    example = make("e1", claim, OTHER_CHUNK, "UNSUPPORTED")
    assert kinds(find_leaks(example, index)) == [KIND_QUESTION]


def test_unrelated_examples_are_clean(index):
    example = make(
        "e1", "Servers are patched monthly by the platform team.", OTHER_CHUNK
    )
    assert find_leaks(example, index) == []


def test_a_small_overlap_is_not_a_leak(index):
    content = "Refunds are discussed here. " + OTHER_CHUNK
    example = make("e1", "Servers are patched monthly by the platform team.", content)
    assert find_leaks(example, index) == []


def test_remove_leaks_keeps_clean_examples_and_counts_by_kind(index):
    clean = make("e1", "Servers are patched monthly by the platform team.", OTHER_CHUNK)
    dirty = make("e2", "Servers are patched monthly by the platform team.", EVAL_CHUNK)
    claim_leak = make(
        "e3",
        "Approved refunds are sent back to the original payment method.",
        OTHER_CHUNK,
    )
    kept, report = remove_leaks([clean, dirty, claim_leak], index)
    assert [e.example_id for e in kept] == ["e1"]
    assert report.checked == 3
    assert report.leaked == 2
    assert report.by_kind == {KIND_PASSAGE: 1, KIND_CLAIM: 1}
    assert len(report.leaks) == 2


def test_an_example_with_two_leaks_counts_once_but_lists_both(index):
    claim = "Approved refunds are sent back to the original payment method."
    both = make("e1", claim, EVAL_CHUNK)
    kept, report = remove_leaks([both], index)
    assert kept == []
    assert report.leaked == 1
    assert len(report.leaks) == 2


def test_an_empty_eval_corpus_flags_nothing(tmp_path):
    index = build_eval_index(tmp_path)
    example = make("e1", "Anything at all goes here today.", EVAL_CHUNK)
    assert find_leaks(example, index) == []


def test_a_one_word_change_of_an_eval_sentence_is_still_flagged_by_its_passage(index):
    changed = EVAL_CHUNK.replace("30 days", "45 days")
    example = make("e1", "Refunds last 45 days.", changed, "CONTRADICTED")
    assert kinds(find_leaks(example, index)) == [KIND_PASSAGE]


def test_a_partly_changed_copy_is_caught_by_the_jaccard_rule(index):
    words = EVAL_CHUNK.split()
    for number in range(20, 25):
        words[number] = "zzz" + str(number)
    example = make("e1", "Servers are patched monthly.", " ".join(words))
    leaks = find_leaks(example, index)
    assert kinds(leaks) == [KIND_PASSAGE]
    assert leaks[0].containment < 0.8
    assert leaks[0].jaccard >= 0.5


def test_a_claim_that_is_a_part_of_an_eval_sentence_is_caught(index):
    claim = "A customer who buys an annual plan can ask for a full refund"
    example = make("e1", claim, OTHER_CHUNK)
    leaks = find_leaks(example, index)
    assert kinds(leaks) == [KIND_CLAIM]
    assert leaks[0].containment >= 0.9
    assert leaks[0].jaccard < 0.7


def test_a_mostly_changed_copy_is_clean(index):
    words = EVAL_CHUNK.split()
    for number in range(8, 22):
        words[number] = "zzz" + str(number)
    example = make("e1", "Servers are patched monthly.", " ".join(words))
    assert find_leaks(example, index) == []


def test_two_leaking_passages_give_one_passage_leak(index):
    first = Passage("a_c01", "a.md", "A", EVAL_CHUNK)
    second = Passage("a_c02", "a.md", "A", EVAL_CHUNK)
    example = Example(
        "e1",
        "synthetic",
        "g",
        "SUPPORTED",
        "Servers are patched monthly.",
        "r",
        [first, second],
    )
    assert kinds(find_leaks(example, index)) == [KIND_PASSAGE]


def test_the_closest_eval_text_is_reported():
    from finetune.leakage import ShingleIndex

    texts = {
        "big": "one two three four five six seven eight nine ten eleven twelve",
        "exact": "one two three four five six seven eight",
    }
    index = ShingleIndex(texts, 5)
    best = index.best(texts["exact"])
    assert best[0] == "exact"
    assert best[1] == 1.0
    assert best[2] == 1.0
    assert index.best("   ") is None
