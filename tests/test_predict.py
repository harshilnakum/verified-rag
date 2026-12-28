import json

from finetune import predict


def make_row(row_id):
    return {
        "id": row_id,
        "label": "SUPPORTED",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u" + row_id},
            {"role": "assistant", "content": "{}"},
        ],
    }


def test_run_writes_one_line_per_row_and_never_shows_the_answer(tmp_path):
    seen = []

    def answer(prompt):
        seen.append(prompt)
        return "SUPPORTED " + prompt[1]["content"]

    out = tmp_path / "p.jsonl"
    predict.run([make_row("a"), make_row("b")], answer, str(out))
    lines = out.read_text().splitlines()
    assert json.loads(lines[0]) == {"id": "a", "prediction": "SUPPORTED ua"}
    assert json.loads(lines[1]) == {"id": "b", "prediction": "SUPPORTED ub"}
    assert len(seen[0]) == 2
    assert seen[0][0]["role"] == "system"
    assert seen[0][1]["role"] == "user"


def test_main_reports_a_missing_data_file(tmp_path, capsys):
    code = predict.main(
        ["--model", "x", "--data", str(tmp_path / "none.jsonl"), "--out", "y"]
    )
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_main_limits_rows_and_uses_the_loaded_model(tmp_path, monkeypatch, capsys):
    data = tmp_path / "d.jsonl"
    with open(data, "w", encoding="utf-8") as handle:
        for name in ["a", "b", "c"]:
            handle.write(json.dumps(make_row(name)) + "\n")
    monkeypatch.setattr(predict, "load_model", lambda path: ("model", "tok"))
    monkeypatch.setattr(predict, "generate", lambda m, t, prompt: "SUPPORTED")
    out = tmp_path / "p.jsonl"
    code = predict.main(
        ["--model", "m", "--data", str(data), "--out", str(out), "--limit", "2"]
    )
    assert code == 0
    assert len(out.read_text().splitlines()) == 2
    assert "wrote 2 predictions" in capsys.readouterr().out
