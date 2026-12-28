import argparse
import json
import re
import sys

from finetune.train_data import DataError, read_rows

LABELS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
NONE = "NONE"


def parse_label(text):
    words = re.findall("[A-Za-z]+", text)
    for word in words:
        upper = word.upper()
        if upper in LABELS:
            return upper
    return NONE


def read_predictions(path):
    result = {}
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for number in range(len(lines)):
        if lines[number].strip() == "":
            continue
        try:
            row = json.loads(lines[number])
        except json.JSONDecodeError:
            raise DataError("bad json on line " + str(number + 1)) from None
        if "id" not in row or "prediction" not in row:
            raise DataError("line " + str(number + 1) + ": need id and prediction")
        if row["id"] in result:
            raise DataError("repeated id " + str(row["id"]))
        result[row["id"]] = row["prediction"]
    return result


def divide(top, bottom):
    if bottom == 0:
        return 0.0
    return top / bottom


def f1_of(precision, recall):
    return divide(2 * precision * recall, precision + recall)


def confusion(gold_rows, predictions):
    table = {}
    for gold in LABELS:
        table[gold] = {}
        for guess in LABELS + [NONE]:
            table[gold][guess] = 0
    for row in gold_rows:
        guess = parse_label(predictions[row["id"]])
        table[row["label"]][guess] += 1
    return table


def per_label(table, label):
    true_positive = table[label][label]
    predicted = 0
    for gold in LABELS:
        predicted += table[gold][label]
    actual = 0
    for guess in LABELS + [NONE]:
        actual += table[label][guess]
    precision = divide(true_positive, predicted)
    recall = divide(true_positive, actual)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1_of(precision, recall),
        "support": actual,
    }


def score(gold_rows, predictions):
    missing = []
    for row in gold_rows:
        if row["id"] not in predictions:
            missing.append(row["id"])
    if missing:
        raise DataError("no prediction for " + str(len(missing)) + " rows")
    table = confusion(gold_rows, predictions)
    labels = {}
    total_f1 = 0.0
    correct = 0
    for label in LABELS:
        labels[label] = per_label(table, label)
        total_f1 += labels[label]["f1"]
        correct += table[label][label]
    return {
        "rows": len(gold_rows),
        "accuracy": divide(correct, len(gold_rows)),
        "macro_f1": total_f1 / len(LABELS),
        "labels": labels,
        "confusion": table,
    }


def render(result):
    lines = []
    lines.append("rows " + str(result["rows"]))
    lines.append("accuracy " + format(result["accuracy"], ".3f"))
    lines.append("macro F1 " + format(result["macro_f1"], ".3f"))
    for label in LABELS:
        item = result["labels"][label]
        text = label
        text += " precision " + format(item["precision"], ".3f")
        text += " recall " + format(item["recall"], ".3f")
        text += " f1 " + format(item["f1"], ".3f")
        text += " n " + str(item["support"])
        lines.append(text)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    try:
        gold_rows = read_rows(args.data)
        predictions = read_predictions(args.predictions)
        result = score(gold_rows, predictions)
    except (DataError, OSError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print(render(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
