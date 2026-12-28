import json

import pytest

from finetune import merge_lora
from finetune.train_config import ConfigError


def make_config(tmp_path, model="some/model"):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"base_model": model}))
    return str(path)


def make_adapter(tmp_path):
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text("{}")
    return str(folder)


def test_check_paths_needs_an_adapter_folder(tmp_path):
    with pytest.raises(ConfigError):
        merge_lora.check_paths(str(tmp_path / "none"), str(tmp_path / "out"))


def test_check_paths_needs_the_adapter_config_file(tmp_path):
    folder = tmp_path / "adapter"
    folder.mkdir()
    with pytest.raises(ConfigError):
        merge_lora.check_paths(str(folder), str(tmp_path / "out"))


def test_check_paths_refuses_a_folder_that_has_files(tmp_path):
    adapter = make_adapter(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.bin").write_text("x")
    with pytest.raises(ConfigError):
        merge_lora.check_paths(adapter, str(out))


def test_check_paths_accepts_an_empty_or_new_folder(tmp_path):
    adapter = make_adapter(tmp_path)
    merge_lora.check_paths(adapter, str(tmp_path / "new"))
    empty = tmp_path / "empty"
    empty.mkdir()
    merge_lora.check_paths(adapter, str(empty))


def test_check_only_prints_the_plan_and_loads_nothing(tmp_path, capsys, monkeypatch):
    def fail(*args):
        raise AssertionError("merge must not run")

    monkeypatch.setattr(merge_lora, "merge", fail)
    adapter = make_adapter(tmp_path)
    code = merge_lora.main(
        [
            "--config",
            make_config(tmp_path),
            "--adapter",
            adapter,
            "--out",
            str(tmp_path / "out"),
            "--check-only",
        ]
    )
    assert code == 0
    assert "base model some/model" in capsys.readouterr().out
    assert (tmp_path / "out").exists() is False


def test_the_placeholder_model_id_is_refused(tmp_path, capsys):
    adapter = make_adapter(tmp_path)
    code = merge_lora.main(
        [
            "--config",
            make_config(tmp_path, "SET_MODEL_ID"),
            "--adapter",
            adapter,
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_main_calls_merge_with_the_three_paths(tmp_path, monkeypatch):
    seen = []

    def record(base, adapter, out):
        seen.append([base, adapter, out])

    monkeypatch.setattr(merge_lora, "merge", record)
    adapter = make_adapter(tmp_path)
    out = str(tmp_path / "out")
    code = merge_lora.main(
        ["--config", make_config(tmp_path), "--adapter", adapter, "--out", out]
    )
    assert code == 0
    assert seen == [["some/model", adapter, out]]
    assert (tmp_path / "out").is_dir()
