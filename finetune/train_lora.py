import argparse
import json
import os
import sys

from finetune.train_config import ConfigError, load_config
from finetune.train_data import (
    DataError,
    encode_all,
    label_counts,
    pad_batch,
    plan_steps,
    read_rows,
)

DATA_DIR = os.path.join("data", "out")
CONFIG_PATH = os.path.join("finetune", "config.json")
OUT_DIR = os.path.join("data", "adapter")


def load_tokenizer(config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(config):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {}
    if config["bf16"]:
        kwargs["torch_dtype"] = torch.bfloat16
    if config["load_in_4bit"]:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(config["base_model"], **kwargs)
    if config["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=config["rank"],
        lora_alpha=config["alpha"],
        lora_dropout=config["dropout"],
        target_modules=config["target_modules"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def make_collator(pad_id):
    import torch

    def collate(features):
        batch = pad_batch(features, pad_id)
        tensors = {}
        for key, value in batch.items():
            tensors[key] = torch.tensor(value)
        return tensors

    return collate


def make_arguments(config, out_dir):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type="cosine",
        bf16=config["bf16"],
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        seed=config["seed"],
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )


def train(config, train_rows, val_rows, out_dir):
    from transformers import Trainer

    tokenizer = load_tokenizer(config)
    train_set, train_dropped = encode_all(train_rows, tokenizer, config["max_length"])
    val_set, val_dropped = encode_all(val_rows, tokenizer, config["max_length"])
    print("dropped too long: train " + str(train_dropped) + " val " + str(val_dropped))
    model = load_model(config)
    trainer = Trainer(
        model=model,
        args=make_arguments(config, out_dir),
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=make_collator(tokenizer.pad_token_id),
    )
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    history = trainer.state.log_history
    with open(os.path.join(out_dir, "log_history.json"), "w") as out:
        json.dump(history, out, indent=2)
    return history


def describe(config, train_rows, val_rows):
    plan = plan_steps(len(train_rows), config)
    return {
        "base_model": config["base_model"],
        "train_labels": label_counts(train_rows),
        "val_labels": label_counts(val_rows),
        "plan": plan,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="train_lora")
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--base-model")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    overrides = {"base_model": args.base_model, "epochs": args.epochs}
    try:
        config = load_config(args.config, overrides)
        train_rows = read_rows(os.path.join(args.data_dir, "train.jsonl"))
        val_rows = read_rows(os.path.join(args.data_dir, "val.jsonl"))
    except (ConfigError, DataError, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(describe(config, train_rows, val_rows), indent=2))
    if args.dry_run:
        return 0
    os.makedirs(args.out, exist_ok=True)
    train(config, train_rows, val_rows, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
