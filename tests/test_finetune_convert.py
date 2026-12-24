import json

import pytest

from finetune.convert import (
    ConvertError,
    anli_label,
    convert_anli,
    convert_halueval,
    halu_claim,
    one_line,
    read_lines,
)
from finetune.example import to_row


def write_rows(tmp_path, name, rows):
    path = tmp_path / name
    text = "\n".join(json.dumps(row) for row in rows)
    path.write_text(text + "\n")
    return path


def test_anli_labels_come_in_three_spellings():
    assert anli_label("e") == "SUPPORTED"
    assert anli_label("n") == "UNSUPPORTED"
    assert anli_label("c") == "CONTRADICTED"
    assert anli_label(0) == "SUPPORTED"
    assert anli_label(1) == "UNSUPPORTED"
    assert anli_label(2) == "CONTRADICTED"
    assert anli_label("Entailment") == "SUPPORTED"
    assert anli_label(" neutral ") == "UNSUPPORTED"
    assert anli_label("contradiction") == "CONTRADICTED"


def test_an_unknown_anli_label_is_an_error():
    with pytest.raises(ConvertError):
        anli_label("maybe")


def test_anli_rows_become_examples(tmp_path):
    path = write_rows(
        tmp_path,
        "anli.jsonl",
        [
            {
                "premise": "The cat sat.\nIt was warm.",
                "hypothesis": "A cat sat.",
                "label": "e",
            },
            {
                "context": "Rain fell all day.",
                "hypothesis": "It was sunny.",
                "label": 2,
            },
        ],
    )
    found = convert_anli(path)
    assert [item.label for item in found] == ["SUPPORTED", "CONTRADICTED"]
    assert found[0].passages[0].content == "The cat sat. It was warm."
    assert found[1].passages[0].content == "Rain fell all day."
    assert found[0].source == "anli"
    assert found[0].example_id == "anli-000000"
    assert found[1].group == "anli_000001"
    assert to_row(found[0])["label"] == "SUPPORTED"


def test_anli_limit_and_empty_rows(tmp_path):
    rows = [{"premise": "", "hypothesis": "x y", "label": "e"}]
    for number in range(5):
        rows.append({"premise": "p" + str(number), "hypothesis": "h", "label": "n"})
    path = write_rows(tmp_path, "anli.jsonl", rows)
    assert len(convert_anli(path)) == 5
    assert len(convert_anli(path, limit=2)) == 2


def test_an_anli_row_without_a_premise_is_an_error(tmp_path):
    path = write_rows(tmp_path, "anli.jsonl", [{"hypothesis": "h", "label": "e"}])
    with pytest.raises(ConvertError):
        convert_anli(path)


def test_halueval_gives_a_pair_per_row(tmp_path):
    path = write_rows(
        tmp_path,
        "halu.jsonl",
        [
            {
                "knowledge": "Paris is the capital of France.",
                "question": "What is the capital of France?",
                "right_answer": "Paris",
                "hallucinated_answer": "Lyon",
            }
        ],
    )
    found = convert_halueval(path)
    assert [item.label for item in found] == ["SUPPORTED", "CONTRADICTED"]
    assert found[0].claim == "What is the capital of France? Paris"
    assert found[1].claim == "What is the capital of France? Lyon"
    assert found[0].group == found[1].group
    assert found[0].example_id == "halueval-000000r"
    assert found[1].example_id == "halueval-000000h"
    assert found[0].passages == found[1].passages


def test_halueval_limit_counts_examples(tmp_path):
    row = {
        "knowledge": "k",
        "question": "q",
        "right_answer": "a",
        "hallucinated_answer": "b",
    }
    path = write_rows(tmp_path, "halu.jsonl", [row, row, row])
    assert len(convert_halueval(path, limit=3)) == 4


def test_a_halueval_row_with_a_missing_key_is_an_error(tmp_path):
    row = {"knowledge": "k", "question": "q", "right_answer": "a"}
    path = write_rows(tmp_path, "halu.jsonl", [row])
    with pytest.raises(ConvertError, match="hallucinated_answer"):
        convert_halueval(path)


def test_bad_json_names_the_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\n\nnot json\n')
    with pytest.raises(ConvertError, match="line 3"):
        read_lines(path)


def test_text_helpers():
    assert one_line("a \n b\t c") == "a b c"
    assert halu_claim("Who? ", " Me\n") == "Who? Me"


def test_halueval_rows_without_knowledge_are_skipped(tmp_path):
    row = {
        "knowledge": "  ",
        "question": "q",
        "right_answer": "a",
        "hallucinated_answer": "b",
    }
    path = write_rows(tmp_path, "halu.jsonl", [row])
    assert convert_halueval(path) == []
