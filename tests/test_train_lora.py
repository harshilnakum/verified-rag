import json
import os

from finetune import train_lora


def row(label):
    return {
        "id": "x",
        "label": label,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
    }


def make_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    train = [row("SUPPORTED"), row("UNSUPPORTED"), row("CONTRADICTED")]
    val = [row("SUPPORTED")]
    for name, rows in [("train", train), ("val", val)]:
        lines = []
        for item in rows:
            lines.append(json.dumps(item))
        (data / (name + ".jsonl")).write_text("\n".join(lines) + "\n")
    return str(data)


def test_a_dry_run_prints_the_plan_and_trains_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        train_lora, "train", lambda *a: (_ for _ in ()).throw(AssertionError)
    )
    data = make_dir(tmp_path)
    code = train_lora.main(["--data-dir", data, "--base-model", "m", "--dry-run"])
    assert code == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["base_model"] == "m"
    assert shown["train_labels"]["SUPPORTED"] == 1
    assert shown["plan"]["examples"] == 3
    assert shown["plan"]["total_steps"] == 2


def test_the_epochs_flag_changes_the_plan(tmp_path, capsys):
    data = make_dir(tmp_path)
    train_lora.main(
        ["--data-dir", data, "--base-model", "m", "--epochs", "5", "--dry-run"]
    )
    shown = json.loads(capsys.readouterr().out)
    assert shown["plan"]["total_steps"] == 5


def test_the_placeholder_model_stops_the_run(tmp_path, capsys):
    data = make_dir(tmp_path)
    assert train_lora.main(["--data-dir", data, "--dry-run"]) == 2
    assert "real model id" in capsys.readouterr().err


def test_a_missing_data_folder_stops_the_run(tmp_path, capsys):
    code = train_lora.main(
        ["--data-dir", str(tmp_path / "none"), "--base-model", "m", "--dry-run"]
    )
    assert code == 2
    assert capsys.readouterr().err != ""


def test_bad_rows_stop_the_run(tmp_path, capsys):
    data = make_dir(tmp_path)
    with open(os.path.join(data, "train.jsonl"), "w") as out:
        out.write("{oops\n")
    code = train_lora.main(["--data-dir", data, "--base-model", "m", "--dry-run"])
    assert code == 2
    assert "bad json" in capsys.readouterr().err


def test_a_real_run_calls_train_with_the_rows_and_the_out_folder(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(train_lora, "train", lambda *a: seen.append(a))
    data = make_dir(tmp_path)
    out = str(tmp_path / "adapter")
    code = train_lora.main(["--data-dir", data, "--base-model", "m", "--out", out])
    assert code == 0
    config, train_rows, val_rows, out_dir = seen[0]
    assert config["base_model"] == "m"
    assert len(train_rows) == 3
    assert len(val_rows) == 1
    assert out_dir == out
    assert os.path.isdir(out)


def test_the_sbatch_script_needs_the_model_variable():
    text = open("finetune/pace/train.sbatch").read()
    assert "BASE_MODEL" in text
    assert "--gres=gpu:1" in text
    assert "set -euo pipefail" in text
