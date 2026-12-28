import argparse
import json
import os
import sys

from finetune.train_data import DataError, read_rows, split_prompt

CONFIG_PATH = os.path.join("finetune", "config.json")
TEST_PATH = os.path.join("data", "out", "test.jsonl")
OUT_PATH = os.path.join("data", "predictions.jsonl")
MAX_NEW_TOKENS = 80


def load_model(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt):
    import torch

    text = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    batch = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = output[0][batch["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def run(rows, answer, out_path):
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in rows:
            prompt, _ = split_prompt(row)
            line = {"id": row["id"], "prediction": answer(prompt)}
            handle.write(json.dumps(line) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default=TEST_PATH)
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    try:
        rows = read_rows(args.data)
    except (DataError, OSError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    if args.limit is not None:
        rows = rows[: args.limit]
    model, tokenizer = load_model(args.model)

    def answer(prompt):
        return generate(model, tokenizer, prompt)

    run(rows, answer, args.out)
    print("wrote " + str(len(rows)) + " predictions to " + args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
