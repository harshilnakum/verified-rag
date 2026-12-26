import json

PLACEHOLDER = "SET_MODEL_ID"
NUMBER_FIELDS = {
    "rank": int,
    "alpha": int,
    "dropout": float,
    "learning_rate": float,
    "epochs": int,
    "batch_size": int,
    "grad_accum": int,
    "max_length": int,
    "warmup_ratio": float,
    "seed": int,
}
DEFAULTS = {
    "base_model": PLACEHOLDER,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "learning_rate": 0.0002,
    "epochs": 2,
    "batch_size": 4,
    "grad_accum": 4,
    "max_length": 2048,
    "warmup_ratio": 0.03,
    "seed": 1,
    "load_in_4bit": True,
    "bf16": True,
}


class ConfigError(ValueError):
    pass


def read_config(path):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise ConfigError("cannot read the config file") from error
    if not isinstance(data, dict):
        raise ConfigError("the config must be an object")
    return data


def merge(data, overrides=None):
    config = dict(DEFAULTS)
    for key, value in data.items():
        if key not in DEFAULTS:
            raise ConfigError("unknown setting " + key)
        config[key] = value
    if overrides is not None:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value
    return config


def check_numbers(config):
    for name, kind in NUMBER_FIELDS.items():
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(name + " must be a number")
        if kind is int and int(value) != value:
            raise ConfigError(name + " must be a whole number")
        if value <= 0 and name != "dropout" and name != "warmup_ratio":
            raise ConfigError(name + " must be above zero")
    if config["dropout"] < 0 or config["dropout"] >= 1:
        raise ConfigError("dropout must be in [0, 1)")
    if config["warmup_ratio"] < 0 or config["warmup_ratio"] >= 1:
        raise ConfigError("warmup_ratio must be in [0, 1)")


def check_config(config):
    model = config["base_model"]
    if not isinstance(model, str) or model.strip() == "":
        raise ConfigError("base_model must be a model id")
    if model == PLACEHOLDER:
        raise ConfigError("set base_model to a real model id")
    check_numbers(config)
    modules = config["target_modules"]
    if not isinstance(modules, list) or len(modules) == 0:
        raise ConfigError("target_modules must be a non-empty list")
    for name in modules:
        if not isinstance(name, str) or name == "":
            raise ConfigError("target_modules must hold names")
    for name in ["load_in_4bit", "bf16"]:
        if not isinstance(config[name], bool):
            raise ConfigError(name + " must be true or false")


def load_config(path, overrides=None):
    config = merge(read_config(path), overrides)
    check_config(config)
    return config
