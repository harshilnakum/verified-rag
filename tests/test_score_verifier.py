import json

import pytest

from finetune import score_verifier
from finetune.score_verifier import NONE, parse_label
from finetune.train_data import DataError


def make_row(row_id, label):
    return {
        "id": row_id,
        "label": label,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": label},
        ],
    }


def write_lines(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_parse_label_reads_the_first_label_word():
    assert parse_label("SUPPORTED") == "SUPPORTED"
    assert parse_label("  contradicted.\n") == "CONTRADICTED"
    assert parse_label("Answer: UNSUPPORTED because") == "UNSUPPORTED"


def test_unsupported_is_not_read_as_supported():
    assert parse_label("UNSUPPORTED") == "UNSUPPORTED"
    assert parse_label("unsupported claim") == "UNSUPPORTED"


def test_parse_label_gives_none_for_other_text():
    assert parse_label("") == NONE
    assert parse_label("I am not sure") == NONE
    assert parse_label("SUPPORTEDX") == NONE


def test_a_perfect_run_scores_one():
    rows = [
        make_row("a", "SUPPORTED"),
        make_row("b", "UNSUPPORTED"),
        make_row("c", "CONTRADICTED"),
    ]
    predictions = {"a": "SUPPORTED", "b": "UNSUPPORTED", "c": "CONTRADICTED"}
    result = score_verifier.score(rows, predictions)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["confusion"]["SUPPORTED"]["SUPPORTED"] == 1


def test_precision_recall_and_f1_for_one_label():
    rows = []
    predictions = {}
    for i in range(4):
        rows.append(make_row("s" + str(i), "SUPPORTED"))
        predictions["s" + str(i)] = "SUPPORTED"
    rows.append(make_row("s4", "SUPPORTED"))
    predictions["s4"] = "UNSUPPORTED"
    rows.append(make_row("u0", "UNSUPPORTED"))
    predictions["u0"] = "SUPPORTED"
    result = score_verifier.score(rows, predictions)
    item = result["labels"]["SUPPORTED"]
    assert item["precision"] == pytest.approx(4 / 5)
    assert item["recall"] == pytest.approx(4 / 5)
    assert item["f1"] == pytest.approx(0.8)
    assert item["support"] == 5
    assert result["accuracy"] == pytest.approx(4 / 6)


def test_an_unreadable_answer_counts_as_wrong_and_hurts_recall():
    rows = [make_row("a", "SUPPORTED"), make_row("b", "SUPPORTED")]
    result = score_verifier.score(rows, {"a": "SUPPORTED", "b": "hmm"})
    assert result["confusion"]["SUPPORTED"][NONE] == 1
    assert result["labels"]["SUPPORTED"]["recall"] == 0.5
    assert result["labels"]["SUPPORTED"]["precision"] == 1.0


def test_a_label_with_no_rows_scores_zero_without_dividing_by_zero():
    rows = [make_row("a", "SUPPORTED")]
    result = score_verifier.score(rows, {"a": "SUPPORTED"})
    assert result["labels"]["CONTRADICTED"]["f1"] == 0.0
    assert result["macro_f1"] == pytest.approx(1 / 3)


def test_a_missing_prediction_is_an_error():
    rows = [make_row("a", "SUPPORTED"), make_row("b", "SUPPORTED")]
    with pytest.raises(DataError):
        score_verifier.score(rows, {"a": "SUPPORTED"})


def test_extra_predictions_are_ignored():
    rows = [make_row("a", "SUPPORTED")]
    result = score_verifier.score(rows, {"a": "SUPPORTED", "z": "UNSUPPORTED"})
    assert result["rows"] == 1
    assert result["accuracy"] == 1.0


def test_read_predictions_rejects_repeats_and_missing_fields(tmp_path):
    path = tmp_path / "p.jsonl"
    write_lines(path, [{"id": "a", "prediction": "x"}, {"id": "a", "prediction": "y"}])
    with pytest.raises(DataError):
        score_verifier.read_predictions(str(path))
    write_lines(path, [{"id": "a"}])
    with pytest.raises(DataError):
        score_verifier.read_predictions(str(path))
    path.write_text("{bad\n")
    with pytest.raises(DataError):
        score_verifier.read_predictions(str(path))


def test_main_prints_and_writes_json(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    preds = tmp_path / "p.jsonl"
    out = tmp_path / "r.json"
    write_lines(data, [make_row("a", "SUPPORTED"), make_row("b", "UNSUPPORTED")])
    write_lines(
        preds,
        [
            {"id": "a", "prediction": "SUPPORTED"},
            {"id": "b", "prediction": "SUPPORTED"},
        ],
    )
    code = score_verifier.main(
        ["--data", str(data), "--predictions", str(preds), "--json", str(out)]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "accuracy 0.500" in text
    saved = json.loads(out.read_text())
    assert saved["rows"] == 2
    assert saved["confusion"]["UNSUPPORTED"]["SUPPORTED"] == 1


def test_main_reports_a_missing_file(tmp_path, capsys):
    code = score_verifier.main(
        ["--data", str(tmp_path / "no.jsonl"), "--predictions", str(tmp_path / "x")]
    )
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_f1_is_the_harmonic_mean_when_precision_and_recall_differ():
    rows = [make_row("a", "SUPPORTED"), make_row("b", "UNSUPPORTED")]
    result = score_verifier.score(rows, {"a": "SUPPORTED", "b": "SUPPORTED"})
    item = result["labels"]["SUPPORTED"]
    assert item["precision"] == 0.5
    assert item["recall"] == 1.0
    assert item["f1"] == pytest.approx(2 / 3)
