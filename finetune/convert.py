import json

from finetune.example import Example, Passage

ANLI_SOURCE = "anli"
HALU_SOURCE = "halueval"
ANLI_LABELS = {
    "e": "SUPPORTED",
    "n": "UNSUPPORTED",
    "c": "CONTRADICTED",
    "0": "SUPPORTED",
    "1": "UNSUPPORTED",
    "2": "CONTRADICTED",
    "entailment": "SUPPORTED",
    "neutral": "UNSUPPORTED",
    "contradiction": "CONTRADICTED",
}
REASONS = {
    "SUPPORTED": "The passage states this.",
    "UNSUPPORTED": "The passage does not say this.",
    "CONTRADICTED": "The passage says something different.",
}


class ConvertError(ValueError):
    pass


def read_lines(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for number in range(len(lines)):
        line = lines[number]
        if line.strip() == "":
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            where = str(path) + " line " + str(number + 1)
            raise ConvertError("bad json in " + where) from None
    return rows


def one_line(text):
    return " ".join(str(text).split())


def make_passage(name, number, text):
    chunk_id = name + "_" + str(number).zfill(6)
    return Passage(chunk_id, name, "", one_line(text))


def anli_label(value):
    key = str(value).strip().lower()
    if key not in ANLI_LABELS:
        raise ConvertError("unknown ANLI label: " + str(value))
    return ANLI_LABELS[key]


def convert_anli(path, limit=None):
    rows = read_lines(path)
    examples = []
    for number in range(len(rows)):
        if limit is not None and len(examples) >= limit:
            break
        row = rows[number]
        premise = row.get("premise", row.get("context"))
        hypothesis = row.get("hypothesis")
        if premise is None or hypothesis is None:
            raise ConvertError("row " + str(number + 1) + " has no premise")
        label = anli_label(row.get("label"))
        claim = one_line(hypothesis)
        if claim == "" or one_line(premise) == "":
            continue
        group = ANLI_SOURCE + "_" + str(number).zfill(6)
        examples.append(
            Example(
                example_id=ANLI_SOURCE + "-" + str(number).zfill(6),
                source=ANLI_SOURCE,
                group=group,
                label=label,
                claim=claim,
                reason=REASONS[label],
                passages=[make_passage(ANLI_SOURCE, number, premise)],
            )
        )
    return examples


def halu_claim(question, answer):
    return one_line(question) + " " + one_line(answer)


def convert_halueval(path, limit=None):
    rows = read_lines(path)
    examples = []
    for number in range(len(rows)):
        if limit is not None and len(examples) >= limit:
            break
        row = rows[number]
        needed = ("knowledge", "question", "right_answer", "hallucinated_answer")
        for key in needed:
            if key not in row:
                raise ConvertError("row " + str(number + 1) + " has no " + key)
        knowledge = one_line(row["knowledge"])
        if knowledge == "":
            continue
        passage = make_passage(HALU_SOURCE, number, knowledge)
        group = HALU_SOURCE + "_" + str(number).zfill(6)
        pairs = (
            ("SUPPORTED", row["right_answer"], "r"),
            ("CONTRADICTED", row["hallucinated_answer"], "h"),
        )
        for label, answer, tag in pairs:
            claim = halu_claim(row["question"], answer)
            examples.append(
                Example(
                    example_id=HALU_SOURCE + "-" + str(number).zfill(6) + tag,
                    source=HALU_SOURCE,
                    group=group,
                    label=label,
                    claim=claim,
                    reason=REASONS[label],
                    passages=[passage],
                )
            )
    return examples
