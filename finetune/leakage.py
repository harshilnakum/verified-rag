from dataclasses import dataclass, field

from finetune.minhash import shingles
from finetune.synthetic import load_chunks
from verified_rag.claims import split_sentences

PASSAGE_SHINGLE = 5
CLAIM_SHINGLE = 3
PASSAGE_CONTAINMENT = 0.8
PASSAGE_JACCARD = 0.5
CLAIM_CONTAINMENT = 0.9
CLAIM_JACCARD = 0.7
KIND_PASSAGE = "passage"
KIND_CLAIM = "claim"
KIND_QUESTION = "question"


@dataclass
class Leak:
    example_id: str
    kind: str
    eval_ref: str
    containment: float
    jaccard: float


@dataclass
class LeakReport:
    checked: int = 0
    leaked: int = 0
    by_kind: dict = field(default_factory=dict)
    leaks: list = field(default_factory=list)


class ShingleIndex:
    def __init__(self, texts, size):
        self.size = size
        self.sets = {}
        self.inverted = {}
        for ref in texts:
            bag = shingles(texts[ref], size)
            self.sets[ref] = bag
            for item in bag:
                self.inverted.setdefault(item, []).append(ref)

    def best(self, text):
        query = shingles(text, self.size)
        if len(query) == 0:
            return None
        shared = {}
        for item in query:
            for ref in self.inverted.get(item, []):
                shared[ref] = shared.get(ref, 0) + 1
        best = None
        for ref in shared:
            both = shared[ref]
            contain = both / len(query)
            union = len(query) + len(self.sets[ref]) - both
            score = both / union
            if best is None or contain + score > best[1] + best[2]:
                best = (ref, contain, score)
        return best


class EvalIndex:
    def __init__(self, chunk_texts, sentence_texts, question_texts):
        self.chunks = ShingleIndex(chunk_texts, PASSAGE_SHINGLE)
        self.sentences = ShingleIndex(sentence_texts, CLAIM_SHINGLE)
        self.questions = ShingleIndex(question_texts, CLAIM_SHINGLE)


def build_eval_index(corpus_folder, questions=None):
    chunk_texts = {}
    sentence_texts = {}
    docs = load_chunks(corpus_folder)
    for stem in docs:
        for chunk in docs[stem]:
            name = stem + "#" + str(chunk.position)
            chunk_texts[name] = chunk.text
            number = 0
            for sentence in split_sentences(chunk.text):
                number += 1
                sentence_texts[name + "." + str(number)] = sentence
    question_texts = {}
    for question in questions or []:
        question_texts[question.id] = question.text
    return EvalIndex(chunk_texts, sentence_texts, question_texts)


def find_leaks(example, index):
    found = []
    for passage in example.passages:
        hit = index.chunks.best(passage.content)
        if hit is not None and is_passage_leak(hit):
            found.append(make_leak(example, KIND_PASSAGE, hit))
            break
    hit = index.sentences.best(example.claim)
    if hit is not None and is_claim_leak(hit):
        found.append(make_leak(example, KIND_CLAIM, hit))
    hit = index.questions.best(example.claim)
    if hit is not None and is_claim_leak(hit):
        found.append(make_leak(example, KIND_QUESTION, hit))
    return found


def is_passage_leak(hit):
    return hit[1] >= PASSAGE_CONTAINMENT or hit[2] >= PASSAGE_JACCARD


def is_claim_leak(hit):
    return hit[1] >= CLAIM_CONTAINMENT or hit[2] >= CLAIM_JACCARD


def make_leak(example, kind, hit):
    return Leak(example.example_id, kind, hit[0], round(hit[1], 3), round(hit[2], 3))


def remove_leaks(examples, index):
    report = LeakReport()
    kept = []
    for example in examples:
        report.checked += 1
        found = find_leaks(example, index)
        if len(found) == 0:
            kept.append(example)
            continue
        report.leaked += 1
        for leak in found:
            report.by_kind[leak.kind] = report.by_kind.get(leak.kind, 0) + 1
            report.leaks.append(leak)
    return kept, report
