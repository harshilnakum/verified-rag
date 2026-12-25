import argparse
import json
import sys
from pathlib import Path

SPLITS = ("train", "val", "test")
CLAIM_MARK = "\nClaim: "
PASSAGE_MARK = "Passages:"
TOKENS_PER_WORD = 1.4
REASON_KINDS = (
    ("The passage states it", "states it"),
    ("The passage does not say", "added detail"),
    ("The passage does not cover", "unrelated sentence"),
    ("The passage says the opposite", "negation"),
    ("The passage names", "entity"),
    ("The passage gives the year", "year"),
    ("The passage says", "number or month"),
)
TOP_DOCUMENTS = 8


class StatsError(ValueError):
    pass


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip() == "":
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                message = str(path) + " line " + str(number) + " is not JSON"
                raise StatsError(message) from error
    return rows


def split_prompt(prompt):
    cut = prompt.rfind(CLAIM_MARK)
    if cut < 0:
        raise StatsError("a prompt has no claim line")
    claim = prompt[cut + len(CLAIM_MARK) :]
    passages = prompt[:cut]
    if passages.startswith(PASSAGE_MARK):
        passages = passages[len(PASSAGE_MARK) :]
    return claim, passages


def read_answer(row):
    try:
        return json.loads(row["messages"][2]["content"])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise StatsError("a row has no readable answer") from error


def reason_kind(reason):
    for start, name in REASON_KINDS:
        if reason.startswith(start):
            return name
    return "other"


def percentile(values, fraction):
    if len(values) == 0:
        return 0
    ordered = sorted(values)
    position = int(round(fraction * (len(ordered) - 1)))
    return ordered[position]


def mean(values):
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)


def bump(counts, key):
    counts[key] = counts.get(key, 0) + 1


def describe_split(rows):
    labels = {}
    sources = {}
    kinds = {}
    groups = set()
    documents = {}
    claim_words = []
    passage_words = []
    claims = set()
    for row in rows:
        claim, passages = split_prompt(row["messages"][1]["content"])
        answer = read_answer(row)
        bump(labels, row["label"])
        bump(sources, row["source"])
        bump(kinds, reason_kind(str(answer.get("reason", ""))))
        groups.add(row["group"])
        bump(documents, row["group"].rsplit("_c", 1)[0])
        claim_words.append(len(claim.split()))
        passage_words.append(len(passages.split()))
        claims.add(claim.strip().lower())
    return {
        "examples": len(rows),
        "labels": dict(sorted(labels.items())),
        "sources": dict(sorted(sources.items())),
        "reasons": dict(sorted(kinds.items())),
        "groups": len(groups),
        "documents": len(documents),
        "top_documents": top_items(documents, TOP_DOCUMENTS),
        "claim_words": summarize(claim_words),
        "passage_words": summarize(passage_words),
        "tokens_per_example": round(
            (mean(claim_words) + mean(passage_words)) * TOKENS_PER_WORD
        ),
        "group_ids": sorted(groups),
        "claims": sorted(claims),
    }


def top_items(counts, limit):
    ranked = sorted(counts.items(), key=sort_key)
    top = []
    for name, count in ranked[:limit]:
        top.append([name, count])
    return top


def sort_key(item):
    return (-item[1], item[0])


def summarize(values):
    return {
        "mean": round(mean(values), 1),
        "median": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": percentile(values, 1.0),
    }


def overlap(parts, key):
    seen = {}
    for name, part in parts.items():
        for item in part[key]:
            seen.setdefault(item, set()).add(name)
    shared = 0
    for names in seen.values():
        if len(names) > 1:
            shared += 1
    return shared


def build_stats(folder):
    folder = Path(folder)
    parts = {}
    for name in SPLITS:
        path = folder / (name + ".jsonl")
        if not path.exists():
            raise StatsError("missing " + str(path))
        parts[name] = describe_split(read_rows(path))
    checks = {
        "groups_in_two_splits": overlap(parts, "group_ids"),
        "claims_in_two_splits": overlap(parts, "claims"),
    }
    for part in parts.values():
        del part["group_ids"]
        del part["claims"]
    return {"splits": parts, "checks": checks}


def render_markdown(stats):
    lines = ["# Verifier dataset statistics", ""]
    lines.append("| Split | Examples | Groups | Documents | Tokens per example |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name in SPLITS:
        part = stats["splits"][name]
        cells = [name, part["examples"], part["groups"], part["documents"]]
        cells.append("about " + str(part["tokens_per_example"]))
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines.append("")
    lines.append("Tokens are estimated as " + str(TOKENS_PER_WORD) + " per word.")
    lines.append("")
    for name in SPLITS:
        lines.extend(render_split(name, stats["splits"][name]))
    lines.append("## Checks")
    lines.append("")
    for key, value in stats["checks"].items():
        lines.append("- " + key.replace("_", " ") + ": " + str(value))
    return "\n".join(lines) + "\n"


def render_split(name, part):
    lines = ["## " + name, ""]
    lines.append("Labels: " + pairs_text(part["labels"]))
    lines.append("")
    lines.append("Sources: " + pairs_text(part["sources"]))
    lines.append("")
    lines.append("How the label was made: " + pairs_text(part["reasons"]))
    lines.append("")
    lines.append("Claim words: " + words_text(part["claim_words"]))
    lines.append("")
    lines.append("Passage words: " + words_text(part["passage_words"]))
    lines.append("")
    top = []
    for document, count in part["top_documents"]:
        top.append(document + " " + str(count))
    lines.append("Largest documents: " + ", ".join(top))
    lines.append("")
    return lines


def pairs_text(counts):
    parts = []
    for key, value in counts.items():
        parts.append(key + " " + str(value))
    return ", ".join(parts)


def words_text(summary):
    return (
        "mean "
        + str(summary["mean"])
        + ", median "
        + str(summary["median"])
        + ", p95 "
        + str(summary["p95"])
        + ", max "
        + str(summary["max"])
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stats")
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    try:
        stats = build_stats(args.dir)
    except (OSError, StatsError) as error:
        print(error, file=sys.stderr)
        return 2
    text = render_markdown(stats)
    if args.out is not None:
        Path(args.out).write_text(text, encoding="utf-8")
    if args.json is not None:
        Path(args.json).write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
