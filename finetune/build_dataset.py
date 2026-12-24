import argparse
import json
import random
import sys
from pathlib import Path

from evals.questions import load_questions
from finetune.convert import ConvertError, convert_anli, convert_halueval
from finetune.dedupe import dedupe
from finetune.example import LABELS, ExampleError, to_row
from finetune.leakage import build_eval_index, remove_leaks
from finetune.synthetic import make_examples

SPLITS = ("train", "val", "test")


class BuildError(ValueError):
    pass


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="build_dataset")
    parser.add_argument("--docs", action="append", default=[])
    parser.add_argument("--eval-corpus", required=True)
    parser.add_argument("--questions")
    parser.add_argument("--anli")
    parser.add_argument("--halueval")
    parser.add_argument("--anli-limit", type=int)
    parser.add_argument("--halueval-limit", type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train", type=int, default=4000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--test", type=int, default=500)
    return parser.parse_args(argv)


def get_id(example):
    return example.example_id


def count_by(examples, name):
    counts = {}
    for example in examples:
        key = getattr(example, name)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def balance_labels(examples, seed, cap=None):
    by_label = {}
    for example in examples:
        by_label.setdefault(example.label, []).append(example)
    if len(by_label) < len(LABELS):
        return []
    smallest = None
    for items in by_label.values():
        if smallest is None or len(items) < smallest:
            smallest = len(items)
    if cap is not None and cap < smallest:
        smallest = cap
    rng = random.Random(seed)
    kept = []
    for label in sorted(by_label):
        items = sorted(by_label[label], key=get_id)
        rng.shuffle(items)
        kept.extend(items[:smallest])
    return sorted(kept, key=get_id)


def balance_splits(placed, sizes, seed):
    result = {}
    for number in range(len(SPLITS)):
        split = SPLITS[number]
        cap = sizes[split] // len(LABELS)
        result[split] = balance_labels(placed[split], seed + number, cap)
    return result


def group_examples(examples):
    groups = {}
    for example in examples:
        groups.setdefault(example.group, []).append(example)
    return groups


def split_groups(examples, sizes, seed):
    groups = group_examples(examples)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    total = sizes["train"] + sizes["val"] + sizes["test"]
    if total <= 0:
        raise BuildError("the split sizes add up to zero")
    wanted = {}
    for split in SPLITS:
        wanted[split] = len(examples) * sizes[split] / total
    placed = {"train": [], "val": [], "test": []}
    for name in names:
        best = None
        gap = None
        for split in SPLITS:
            if wanted[split] == 0:
                continue
            left = (wanted[split] - len(placed[split])) / wanted[split]
            if gap is None or left > gap:
                gap = left
                best = split
        placed[best].extend(groups[name])
    return placed


def check_disjoint(placed):
    seen = {}
    for split in SPLITS:
        for example in placed[split]:
            before = seen.get(example.group)
            if before is not None and before != split:
                raise BuildError("group in two splits: " + example.group)
            seen[example.group] = split


def collect(args):
    examples = []
    for folder in args.docs:
        if not Path(folder).is_dir():
            raise BuildError("not a folder: " + folder)
        examples.extend(make_examples(folder, args.seed))
    if args.anli:
        examples.extend(convert_anli(args.anli, args.anli_limit))
    if args.halueval:
        examples.extend(convert_halueval(args.halueval, args.halueval_limit))
    if len(examples) == 0:
        raise BuildError("no examples: give --docs, --anli or --halueval")
    for example in examples:
        example.check()
    return examples


def make_stats(counts, report_dedupe, report_leaks, placed, args):
    stats = {
        "seed": args.seed,
        "before_cleaning": counts,
        "exact_duplicates_removed": report_dedupe.exact_dropped,
        "near_duplicates_removed": report_dedupe.near_dropped,
        "leaks_removed": report_leaks.leaked,
        "leaks_by_kind": report_leaks.by_kind,
        "splits": {},
    }
    for split in SPLITS:
        items = placed[split]
        stats["splits"][split] = {
            "examples": len(items),
            "groups": len(group_examples(items)),
            "labels": count_by(items, "label"),
            "sources": count_by(items, "source"),
        }
    return stats


def build(args):
    examples = collect(args)
    counts = {"examples": len(examples), "sources": count_by(examples, "source")}
    kept, report_dedupe = dedupe(examples, seed=args.seed)
    questions = []
    if args.questions:
        questions = load_questions(args.questions)
    index = build_eval_index(args.eval_corpus, questions)
    kept, report_leaks = remove_leaks(kept, index)
    sizes = {"train": args.train, "val": args.val, "test": args.test}
    placed = split_groups(kept, sizes, args.seed)
    placed = balance_splits(placed, sizes, args.seed)
    check_disjoint(placed)
    stats = make_stats(counts, report_dedupe, report_leaks, placed, args)
    return placed, stats


def write_all(placed, stats, out):
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        lines = []
        for example in placed[split]:
            lines.append(json.dumps(to_row(example), ensure_ascii=False))
        text = "\n".join(lines)
        if text != "":
            text = text + "\n"
        (folder / (split + ".jsonl")).write_text(text, encoding="utf-8")
    text = json.dumps(stats, indent=2, sort_keys=True) + "\n"
    (folder / "stats.json").write_text(text, encoding="utf-8")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    args = parse_args(argv)
    try:
        placed, stats = build(args)
    except (BuildError, ConvertError, ExampleError, OSError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    write_all(placed, stats, args.out)
    for split in SPLITS:
        print(split + ": " + str(stats["splits"][split]["examples"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
