import json
import math

IGNORE = -100
ROLES = ["system", "user", "assistant"]


class DataError(ValueError):
    pass


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for number in range(len(lines)):
        if lines[number].strip() == "":
            continue
        try:
            row = json.loads(lines[number])
        except json.JSONDecodeError:
            raise DataError("bad json on line " + str(number + 1)) from None
        check_row(row, number + 1)
        rows.append(row)
    return rows


def check_row(row, number):
    where = "line " + str(number)
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise DataError(where + ": expected 3 messages")
    for i in range(3):
        message = messages[i]
        if message.get("role") != ROLES[i]:
            raise DataError(where + ": roles must be system, user, assistant")
        if not isinstance(message.get("content"), str) or message["content"] == "":
            raise DataError(where + ": empty message")
    if row.get("label") not in ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]:
        raise DataError(where + ": unknown label")


def split_prompt(row):
    messages = row["messages"]
    prompt = [messages[0], messages[1]]
    completion = messages[2]["content"]
    return prompt, completion


def encode_row(row, tokenizer, max_length):
    prompt, completion = split_prompt(row)
    prompt_text = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(prompt_text)
    completion_ids = tokenizer.encode(completion)
    completion_ids.append(tokenizer.eos_token_id)
    ids = prompt_ids + completion_ids
    if len(ids) > max_length:
        return None
    labels = []
    for _ in prompt_ids:
        labels.append(IGNORE)
    for token in completion_ids:
        labels.append(token)
    mask = []
    for _ in ids:
        mask.append(1)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def encode_all(rows, tokenizer, max_length):
    features = []
    dropped = 0
    for row in rows:
        feature = encode_row(row, tokenizer, max_length)
        if feature is None:
            dropped += 1
        else:
            features.append(feature)
    return features, dropped


def pad_batch(features, pad_id):
    longest = 0
    for feature in features:
        longest = max(longest, len(feature["input_ids"]))
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for feature in features:
        gap = longest - len(feature["input_ids"])
        batch["input_ids"].append(feature["input_ids"] + [pad_id] * gap)
        batch["attention_mask"].append(feature["attention_mask"] + [0] * gap)
        batch["labels"].append(feature["labels"] + [IGNORE] * gap)
    return batch


def label_counts(rows):
    counts = {}
    for row in rows:
        label = row["label"]
        counts[label] = counts.get(label, 0) + 1
    return counts


def plan_steps(count, config):
    per_step = config["batch_size"] * config["grad_accum"]
    per_epoch = math.ceil(count / per_step)
    return {
        "examples": count,
        "examples_per_step": per_step,
        "steps_per_epoch": per_epoch,
        "total_steps": per_epoch * config["epochs"],
    }
