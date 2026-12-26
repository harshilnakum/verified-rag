import json

import pytest

from finetune import train_config
from finetune.train_config import ConfigError


def write(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return str(path)


def good(**extra):
    data = {"base_model": "org/model"}
    data.update(extra)
    return data


def test_defaults_fill_in_missing_settings(tmp_path):
    config = train_config.load_config(write(tmp_path, good()))
    assert config["rank"] == 16
    assert config["epochs"] == 2
    assert config["load_in_4bit"] is True


def test_the_file_overrides_the_defaults(tmp_path):
    config = train_config.load_config(write(tmp_path, good(rank=8)))
    assert config["rank"] == 8


def test_a_command_line_override_wins_over_the_file(tmp_path):
    path = write(tmp_path, good(epochs=3))
    config = train_config.load_config(path, {"epochs": 1, "base_model": None})
    assert config["epochs"] == 1
    assert config["base_model"] == "org/model"


def test_the_placeholder_model_is_refused(tmp_path):
    path = write(tmp_path, {"base_model": "SET_MODEL_ID"})
    with pytest.raises(ConfigError, match="real model id"):
        train_config.load_config(path)


def test_the_placeholder_can_be_replaced_from_the_command_line(tmp_path):
    path = write(tmp_path, {"base_model": "SET_MODEL_ID"})
    config = train_config.load_config(path, {"base_model": "org/x"})
    assert config["base_model"] == "org/x"


def test_an_unknown_setting_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="unknown setting lr"):
        train_config.load_config(write(tmp_path, good(lr=1)))


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        train_config.load_config(str(tmp_path / "none.json"))


def test_bad_json_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("{")
    with pytest.raises(ConfigError, match="cannot read"):
        train_config.load_config(str(path))


def test_a_list_instead_of_an_object_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("[]")
    with pytest.raises(ConfigError, match="must be an object"):
        train_config.load_config(str(path))


@pytest.mark.parametrize("name", ["rank", "alpha", "epochs", "batch_size"])
def test_numbers_must_be_above_zero(tmp_path, name):
    with pytest.raises(ConfigError, match="above zero"):
        train_config.load_config(write(tmp_path, good(**{name: 0})))


def test_the_learning_rate_must_be_above_zero(tmp_path):
    with pytest.raises(ConfigError, match="learning_rate"):
        train_config.load_config(write(tmp_path, good(learning_rate=-1.0)))


def test_a_whole_number_setting_refuses_a_fraction(tmp_path):
    with pytest.raises(ConfigError, match="whole number"):
        train_config.load_config(write(tmp_path, good(rank=2.5)))


def test_a_number_setting_refuses_text_and_booleans(tmp_path):
    with pytest.raises(ConfigError, match="must be a number"):
        train_config.load_config(write(tmp_path, good(rank="8")))
    with pytest.raises(ConfigError, match="must be a number"):
        train_config.load_config(write(tmp_path, good(rank=True)))


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_dropout_stays_below_one(tmp_path, value):
    with pytest.raises(ConfigError, match="dropout"):
        train_config.load_config(write(tmp_path, good(dropout=value)))


def test_zero_dropout_and_zero_warmup_are_allowed(tmp_path):
    path = write(tmp_path, good(dropout=0, warmup_ratio=0))
    config = train_config.load_config(path)
    assert config["dropout"] == 0


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_warmup_stays_below_one(tmp_path, value):
    with pytest.raises(ConfigError, match="warmup_ratio"):
        train_config.load_config(write(tmp_path, good(warmup_ratio=value)))


@pytest.mark.parametrize("value", ["", 5, None])
def test_the_model_id_must_be_a_name(tmp_path, value):
    with pytest.raises(ConfigError, match="model id"):
        train_config.load_config(write(tmp_path, {"base_model": value}))


@pytest.mark.parametrize("value", [[], "q_proj", [""], [1]])
def test_target_modules_must_be_names(tmp_path, value):
    with pytest.raises(ConfigError, match="target_modules"):
        train_config.load_config(write(tmp_path, good(target_modules=value)))


@pytest.mark.parametrize("name", ["load_in_4bit", "bf16"])
def test_flags_must_be_booleans(tmp_path, name):
    with pytest.raises(ConfigError, match="true or false"):
        train_config.load_config(write(tmp_path, good(**{name: 1})))


def test_the_committed_config_only_lacks_the_model_id():
    with pytest.raises(ConfigError, match="real model id"):
        train_config.load_config("finetune/config.json")
    config = train_config.load_config("finetune/config.json", {"base_model": "m"})
    assert config["rank"] == 16
