from dataclasses import dataclass, field

from finetune.minhash import LshIndex, MinHasher, jaccard, shingles, words_of

CLAIM_SHINGLE = 3
NEAR_THRESHOLD = 0.85


@dataclass
class DedupeReport:
    kept: int = 0
    exact_dropped: int = 0
    near_dropped: int = 0
    dropped_ids: list = field(default_factory=list)


def exact_key(example):
    words = words_of(example.claim)
    return example.label + "|" + " ".join(words)


def dedupe(examples, threshold=NEAR_THRESHOLD, seed=1):
    report = DedupeReport()
    hasher = MinHasher(seed=seed)
    seen = set()
    kept = []
    indexes = {}
    sets = {}
    for example in examples:
        key = exact_key(example)
        if key in seen:
            report.exact_dropped += 1
            report.dropped_ids.append(example.example_id)
            continue
        seen.add(key)
        bag = shingles(example.claim, CLAIM_SHINGLE)
        sig = hasher.signature(bag)
        index = indexes.setdefault(example.label, LshIndex())
        if is_near_copy(index, sets, sig, bag, threshold):
            report.near_dropped += 1
            report.dropped_ids.append(example.example_id)
            continue
        index.add(example.example_id, sig)
        sets[example.example_id] = bag
        kept.append(example)
    report.kept = len(kept)
    return kept, report


def is_near_copy(index, sets, sig, bag, threshold):
    for other in index.candidates(sig):
        if jaccard(bag, sets[other]) >= threshold:
            return True
    return False
