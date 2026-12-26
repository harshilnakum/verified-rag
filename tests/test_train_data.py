import json

import pytest

from finetune import train_data
from finetune.train_data import IGNORE, DataError


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        text = ""
        for message in messages:
            text += message["role"] + ":" + message["content"] + "|"
        return text + "assistant:"

    def encode(self, text):
        ids = []
        for char in text:
            ids.append(ord(char))
        return ids


def make_row(label="SUPPORTED", answer="ok"):
    return {
        "id": "x-1",
        "label": label,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": answer},
        ],
    }


def write_rows(tmp_path, rows):
    path = tmp_path / "rows.jsonl"
    lines = []
    for row in rows:
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_rows_are_read_in_order(tmp_path):
    rows = [make_row("SUPPORTED"), make_row("CONTRADICTED")]
    got = train_data.read_rows(write_rows(tmp_path, rows))
    assert got == rows


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(make_row()) + "\n\n\n")
    assert len(train_data.read_rows(str(path))) == 1


def test_bad_json_names_the_line(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(make_row()) + "\n{oops\n")
    with pytest.raises(DataError, match="line 2"):
        train_data.read_rows(str(path))


def test_the_wrong_number_of_messages_is_refused(tmp_path):
    row = make_row()
    row["messages"].pop()
    with pytest.raises(DataError, match="3 messages"):
        train_data.read_rows(write_rows(tmp_path, [row]))


def test_the_wrong_role_order_is_refused(tmp_path):
    row = make_row()
    row["messages"][0]["role"] = "user"
    with pytest.raises(DataError, match="roles"):
        train_data.read_rows(write_rows(tmp_path, [row]))


def test_an_empty_message_is_refused(tmp_path):
    row = make_row(answer="")
    with pytest.raises(DataError, match="empty message"):
        train_data.read_rows(write_rows(tmp_path, [row]))


def test_an_unknown_label_is_refused(tmp_path):
    with pytest.raises(DataError, match="unknown label"):
        train_data.read_rows(write_rows(tmp_path, [make_row("MAYBE")]))


def test_the_prompt_has_system_and_user_only():
    prompt, completion = train_data.split_prompt(make_row(answer="done"))
    assert [m["role"] for m in prompt] == ["system", "user"]
    assert completion == "done"


def test_the_prompt_is_masked_and_the_answer_is_not():
    feature = train_data.encode_row(make_row(answer="ok"), FakeTokenizer(), 1000)
    ids = feature["input_ids"]
    labels = feature["labels"]
    prompt_len = len("system:s|user:u|assistant:")
    assert len(ids) == prompt_len + 3
    assert labels[:prompt_len] == [IGNORE] * prompt_len
    assert labels[prompt_len:] == [ord("o"), ord("k"), 99]
    assert ids[prompt_len:] == labels[prompt_len:]


def test_the_answer_ends_with_the_end_token():
    feature = train_data.encode_row(make_row(), FakeTokenizer(), 1000)
    assert feature["input_ids"][-1] == 99
    assert feature["labels"][-1] == 99


def test_the_attention_mask_is_all_ones():
    feature = train_data.encode_row(make_row(), FakeTokenizer(), 1000)
    assert feature["attention_mask"] == [1] * len(feature["input_ids"])


def test_a_row_over_the_limit_is_dropped():
    tokenizer = FakeTokenizer()
    exact = len(train_data.encode_row(make_row(), tokenizer, 1000)["input_ids"])
    assert train_data.encode_row(make_row(), tokenizer, exact) is not None
    assert train_data.encode_row(make_row(), tokenizer, exact - 1) is None


def test_encode_all_counts_the_dropped_rows():
    rows = [make_row(answer="ok"), make_row(answer="a much longer answer")]
    limit = len(train_data.encode_row(rows[0], FakeTokenizer(), 1000)["input_ids"])
    features, dropped = train_data.encode_all(rows, FakeTokenizer(), limit)
    assert len(features) == 1
    assert dropped == 1


def test_padding_makes_every_row_the_same_length():
    short = {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [IGNORE, 2]}
    long = {
        "input_ids": [1, 2, 3, 4],
        "attention_mask": [1, 1, 1, 1],
        "labels": [IGNORE, 2, 3, 4],
    }
    batch = train_data.pad_batch([short, long], 0)
    assert batch["input_ids"] == [[1, 2, 0, 0], [1, 2, 3, 4]]
    assert batch["attention_mask"] == [[1, 1, 0, 0], [1, 1, 1, 1]]
    assert batch["labels"] == [[IGNORE, 2, IGNORE, IGNORE], [IGNORE, 2, 3, 4]]


def test_padding_uses_the_given_pad_id():
    feature = {"input_ids": [5], "attention_mask": [1], "labels": [5]}
    longer = {"input_ids": [5, 6], "attention_mask": [1, 1], "labels": [5, 6]}
    batch = train_data.pad_batch([feature, longer], 7)
    assert batch["input_ids"][0] == [5, 7]


def test_label_counts():
    rows = [make_row("SUPPORTED"), make_row("SUPPORTED"), make_row("CONTRADICTED")]
    assert train_data.label_counts(rows) == {"SUPPORTED": 2, "CONTRADICTED": 1}


def test_the_step_plan_rounds_up():
    config = {"batch_size": 4, "grad_accum": 4, "epochs": 2}
    plan = train_data.plan_steps(3999, config)
    assert plan == {
        "examples": 3999,
        "examples_per_step": 16,
        "steps_per_epoch": 250,
        "total_steps": 500,
    }


def test_the_step_plan_for_an_exact_fit():
    config = {"batch_size": 2, "grad_accum": 5, "epochs": 3}
    assert train_data.plan_steps(20, config)["steps_per_epoch"] == 2
