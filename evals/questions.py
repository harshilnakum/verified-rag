import json
from dataclasses import dataclass
from pathlib import Path

from evals.metrics import is_covered

KINDS = ("single_hop", "multi_hop", "unanswerable")
KEYS = ("id", "question", "kind", "evidence")
SUFFIXES = (".md", ".markdown", ".html", ".htm", ".pdf")


class QuestionError(ValueError):
    pass


@dataclass
class Question:
    id: str
    text: str
    kind: str
    evidence: list


def load_questions(path):
    questions = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for number in range(len(lines)):
        line = lines[number]
        if line.strip() == "":
            continue
        where = "line " + str(number + 1)
        question = parse_question(line, where)
        if question.id in seen:
            raise QuestionError(where + ": duplicate id " + question.id)
        seen.add(question.id)
        questions.append(question)
    return questions


def parse_question(line, where):
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise QuestionError(where + ": bad JSON") from error
    if not isinstance(row, dict):
        raise QuestionError(where + ": expected an object")
    for key in row:
        if key not in KEYS:
            raise QuestionError(where + ": unknown key " + str(key))
    for key in KEYS:
        if key not in row:
            raise QuestionError(where + ": missing key " + key)
    if not isinstance(row["id"], str) or row["id"] == "":
        raise QuestionError(where + ": id must be text")
    if not isinstance(row["question"], str) or row["question"].strip() == "":
        raise QuestionError(where + ": question must be text")
    if row["kind"] not in KINDS:
        raise QuestionError(where + ": unknown kind " + str(row["kind"]))
    evidence = check_evidence_list(row, where)
    return Question(row["id"], row["question"], row["kind"], evidence)


def check_evidence_list(row, where):
    evidence = row["evidence"]
    if not isinstance(evidence, list):
        raise QuestionError(where + ": evidence must be a list")
    for phrase in evidence:
        if not isinstance(phrase, str) or phrase.strip() == "":
            raise QuestionError(where + ": evidence must be text")
    kind = row["kind"]
    if kind == "unanswerable" and len(evidence) != 0:
        raise QuestionError(where + ": unanswerable needs no evidence")
    if kind == "single_hop" and len(evidence) != 1:
        raise QuestionError(where + ": single_hop needs one phrase")
    if kind == "multi_hop" and len(evidence) < 2:
        raise QuestionError(where + ": multi_hop needs two phrases")
    return evidence


def load_corpus(folder):
    corpus = {}
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in SUFFIXES:
            corpus[path.name] = path.read_bytes()
    if len(corpus) == 0:
        raise QuestionError("no documents in " + str(folder))
    return corpus


def find_missing_evidence(questions, corpus):
    texts = []
    for data in corpus.values():
        texts.append(data.decode("utf-8", errors="ignore"))
    missing = []
    for question in questions:
        for phrase in question.evidence:
            if is_covered(phrase, texts) is False:
                missing.append((question.id, phrase))
    return missing
