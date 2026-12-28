import argparse
import os
import sys

from finetune.train_config import ConfigError, load_config

CONFIG_PATH = os.path.join("finetune", "config.json")
ADAPTER_DIR = os.path.join("data", "adapter")
MERGED_DIR = os.path.join("data", "merged")


def check_paths(adapter_dir, out_dir):
    if os.path.isdir(adapter_dir) is False:
        raise ConfigError("adapter folder not found: " + adapter_dir)
    config_file = os.path.join(adapter_dir, "adapter_config.json")
    if os.path.isfile(config_file) is False:
        raise ConfigError("no adapter_config.json in " + adapter_dir)
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise ConfigError("output folder is not empty: " + out_dir)


def merge(base_model, adapter_dir, out_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(out_dir)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--adapter", default=ADAPTER_DIR)
    parser.add_argument("--out", default=MERGED_DIR)
    parser.add_argument("--base-model")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, {"base_model": args.base_model})
        check_paths(args.adapter, args.out)
    except ConfigError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print("base model " + config["base_model"])
    print("adapter " + args.adapter)
    print("output " + args.out)
    if args.check_only:
        return 0
    os.makedirs(args.out, exist_ok=True)
    merge(config["base_model"], args.adapter, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
