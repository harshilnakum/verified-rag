import json
import os

import pytest

from evals.metrics import (
    Outcome,
    all_evidence_found,
    evaluate,
    is_covered,
    normalize,
)
from evals.questions import (
    Question,
    QuestionError,
    find_missing_evidence,
    load_corpus,
    load_questions,
)
from evals.run_retrieval import CONFIGS, main, percent
from fakes import HashEmbedder, OverlapReranker

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

needs_database = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="TEST_DATABASE_URL is not set",
)


def question(question_id, kind, evidence):
    return Question(question_id, "text of " + question_id, kind, evidence)


def write_lines(path, rows):
    lines = []
    for row in rows:
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n")


def good_row(question_id="q1", kind="single_hop", evidence=None):
    if evidence is None:
        evidence = ["a phrase"]
    return {
        "id": question_id,
        "question": "What?",
        "kind": kind,
        "evidence": evidence,
    }


def test_normalize_lowercases_and_collapses_spaces():
    assert normalize("  Pro   Plan\n costs ") == "pro plan costs"


def test_phrase_is_found_in_any_text():
    texts = ["nothing here", "The Pro plan  costs $12"]
    assert is_covered("pro plan costs", texts)
    assert not is_covered("business plan", texts)


def test_multi_hop_needs_every_phrase_but_not_in_one_chunk():
    item = question("m", "multi_hop", ["alpha beta", "gamma delta"])
    assert all_evidence_found(item, ["alpha beta", "gamma delta"])
    assert not all_evidence_found(item, ["alpha beta"])


def test_evaluate_counts_hits_per_kind():
    items = [
        question("s1", "single_hop", ["one"]),
        question("s2", "single_hop", ["two"]),
        question("m1", "multi_hop", ["three", "four"]),
    ]
    outcomes = {
        "s1": Outcome(["one"]),
        "s2": Outcome(["nothing"]),
        "m1": Outcome(["three", "four"]),
    }
    scores = evaluate(items, outcomes, 5, False)
    assert scores["recall_single_hop"] == 0.5
    assert scores["recall_multi_hop"] == 1.0
    assert scores["recall_all"] == pytest.approx(2 / 3)


def test_evaluate_ignores_hits_after_position_k():
    items = [question("s1", "single_hop", ["one"])]
    outcomes = {"s1": Outcome(["a", "b", "c", "one"])}
    assert evaluate(items, outcomes, 3, False)["recall_all"] == 0.0
    assert evaluate(items, outcomes, 4, False)["recall_all"] == 1.0


def test_evaluate_scores_refusals_when_the_config_can_refuse():
    items = [
        question("u1", "unanswerable", []),
        question("u2", "unanswerable", []),
        question("s1", "single_hop", ["one"]),
        question("s2", "single_hop", ["two"]),
    ]
    outcomes = {
        "u1": Outcome([], True),
        "u2": Outcome(["x"], False),
        "s1": Outcome(["one"], False),
        "s2": Outcome([], True),
    }
    scores = evaluate(items, outcomes, 5, True)
    assert scores["refusal_accuracy"] == 0.5
    assert scores["false_refusal_rate"] == 0.5


def test_evaluate_without_refusal_support_gives_none():
    items = [question("u1", "unanswerable", [])]
    scores = evaluate(items, {"u1": Outcome([])}, 5, False)
    assert scores["refusal_accuracy"] is None
    assert scores["false_refusal_rate"] is None


def test_evaluate_with_no_questions_of_a_kind_gives_none():
    items = [question("s1", "single_hop", ["one"])]
    scores = evaluate(items, {"s1": Outcome(["one"])}, 5, False)
    assert scores["recall_multi_hop"] is None


def test_percent_formats_numbers_and_none():
    assert percent(0.5) == "50.0%"
    assert percent(1 / 3) == "33.3%"
    assert percent(None) == "n/a"


def test_load_questions_reads_rows_and_skips_blank_lines(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        json.dumps(good_row("a")) + "\n\n" + json.dumps(good_row("b")) + "\n"
    )
    loaded = load_questions(path)
    assert [item.id for item in loaded] == ["a", "b"]
    assert loaded[0].text == "What?"


def test_bad_json_reports_the_line_number(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(good_row()) + "\n{oops\n")
    with pytest.raises(QuestionError, match="line 2"):
        load_questions(path)


def test_unknown_key_is_rejected(tmp_path):
    row = good_row()
    row["extra"] = 1
    path = tmp_path / "q.jsonl"
    write_lines(path, [row])
    with pytest.raises(QuestionError, match="unknown key"):
        load_questions(path)


def test_missing_key_is_rejected(tmp_path):
    row = good_row()
    del row["kind"]
    path = tmp_path / "q.jsonl"
    write_lines(path, [row])
    with pytest.raises(QuestionError, match="missing key"):
        load_questions(path)


def test_duplicate_id_is_rejected(tmp_path):
    path = tmp_path / "q.jsonl"
    write_lines(path, [good_row("a"), good_row("a")])
    with pytest.raises(QuestionError, match="duplicate"):
        load_questions(path)


def test_unknown_kind_is_rejected(tmp_path):
    path = tmp_path / "q.jsonl"
    write_lines(path, [good_row(kind="hard")])
    with pytest.raises(QuestionError, match="kind"):
        load_questions(path)


def test_evidence_count_must_match_the_kind(tmp_path):
    bad_rows = [
        good_row(kind="single_hop", evidence=["a", "b"]),
        good_row(kind="multi_hop", evidence=["a"]),
        good_row(kind="unanswerable", evidence=["a"]),
        good_row(kind="single_hop", evidence=[]),
    ]
    for row in bad_rows:
        path = tmp_path / "q.jsonl"
        write_lines(path, [row])
        with pytest.raises(QuestionError):
            load_questions(path)


def test_evidence_must_be_a_list_of_text(tmp_path):
    path = tmp_path / "q.jsonl"
    write_lines(path, [good_row(evidence="a phrase")])
    with pytest.raises(QuestionError):
        load_questions(path)
    write_lines(path, [good_row(evidence=[5])])
    with pytest.raises(QuestionError):
        load_questions(path)


def test_load_corpus_reads_documents_and_skips_other_files(tmp_path):
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "b.html").write_text("<p>beta</p>")
    (tmp_path / "notes.txt").write_text("skip me")
    corpus = load_corpus(tmp_path)
    assert list(corpus) == ["a.md", "b.html"]
    assert corpus["a.md"] == b"alpha"


def test_empty_corpus_folder_is_an_error(tmp_path):
    with pytest.raises(QuestionError):
        load_corpus(tmp_path)


def test_missing_evidence_is_listed():
    items = [
        question("s1", "single_hop", ["The   Pro plan"]),
        question("s2", "single_hop", ["not there"]),
    ]
    corpus = {"a.md": b"the pro plan costs money"}
    assert find_missing_evidence(items, corpus) == [("s2", "not there")]


def test_shipped_questions_are_valid_and_balanced():
    items = load_questions("evals/questions.jsonl")
    kinds = {}
    for item in items:
        kinds[item.kind] = kinds.get(item.kind, 0) + 1
    assert kinds == {"single_hop": 8, "multi_hop": 5, "unanswerable": 5}


def test_every_shipped_evidence_phrase_is_in_the_shipped_corpus():
    items = load_questions("evals/questions.jsonl")
    corpus = load_corpus("evals/corpus")
    assert find_missing_evidence(items, corpus) == []


@needs_database
def test_cli_runs_every_config_and_writes_a_report(tmp_path, capsys):
    out = tmp_path / "report.md"
    code = main(
        ["--database-url", DATABASE_URL, "--out", str(out)],
        HashEmbedder(),
        OverlapReranker(),
    )
    assert code == 0
    text = capsys.readouterr().out
    for name in CONFIGS:
        assert "| " + name + " |" in text
    assert out.read_text().strip() == text.strip()


@needs_database
def test_cli_finds_most_answers_with_simple_fake_models(capsys):
    code = main(["--database-url", DATABASE_URL], HashEmbedder(), OverlapReranker())
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    hybrid = [line for line in lines if line.startswith("| hybrid |")][0]
    cells = [cell.strip() for cell in hybrid.strip("|").split("|")]
    assert float(cells[3].rstrip("%")) >= 50.0


@needs_database
def test_cli_can_run_twice_on_the_same_database(capsys):
    args = ["--database-url", DATABASE_URL]
    assert main(args, HashEmbedder(), OverlapReranker()) == 0
    first = capsys.readouterr().out
    assert main(args, HashEmbedder(), OverlapReranker()) == 0
    assert capsys.readouterr().out == first


def test_cli_exits_two_for_a_missing_questions_file(tmp_path):
    code = main(["--questions", str(tmp_path / "none.jsonl")])
    assert code == 2


def test_cli_exits_two_when_evidence_is_not_in_the_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("# Title\n\nSome text.\n")
    questions = tmp_path / "q.jsonl"
    write_lines(questions, [good_row(evidence=["absent phrase"])])
    code = main(["--corpus", str(corpus), "--questions", str(questions)])
    assert code == 2
