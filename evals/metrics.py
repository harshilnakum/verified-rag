from dataclasses import dataclass


@dataclass
class Outcome:
    texts: list
    refused: bool = False


def normalize(text):
    return " ".join(text.lower().split())


def is_covered(phrase, texts):
    wanted = normalize(phrase)
    for text in texts:
        if wanted in normalize(text):
            return True
    return False


def all_evidence_found(question, texts):
    for phrase in question.evidence:
        if is_covered(phrase, texts) is False:
            return False
    return True


def evaluate(questions, outcomes, k, can_refuse):
    single = Counter()
    multi = Counter()
    refused_ok = Counter()
    refused_wrong = Counter()
    for question in questions:
        outcome = outcomes[question.id]
        top = outcome.texts[:k]
        if question.kind == "unanswerable":
            refused_ok.add(outcome.refused)
            continue
        refused_wrong.add(outcome.refused)
        found = all_evidence_found(question, top)
        if question.kind == "single_hop":
            single.add(found)
        else:
            multi.add(found)
    answerable = Counter()
    answerable.total = single.total + multi.total
    answerable.hits = single.hits + multi.hits
    scores = {
        "k": k,
        "recall_single_hop": single.rate(),
        "recall_multi_hop": multi.rate(),
        "recall_all": answerable.rate(),
        "refusal_accuracy": None,
        "false_refusal_rate": None,
    }
    if can_refuse:
        scores["refusal_accuracy"] = refused_ok.rate()
        scores["false_refusal_rate"] = refused_wrong.rate()
    return scores


class Counter:
    def __init__(self):
        self.total = 0
        self.hits = 0

    def add(self, flag):
        self.total += 1
        if flag:
            self.hits += 1

    def rate(self):
        if self.total == 0:
            return None
        return self.hits / self.total
