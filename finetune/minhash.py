import hashlib
import random
import re

WORD = re.compile(r"\w+")
PRIME = (1 << 61) - 1
MAX_HASH = (1 << 61) - 1


def words_of(text):
    return WORD.findall(text.lower())


def shingles(text, size):
    words = words_of(text)
    if len(words) == 0:
        return set()
    if len(words) < size:
        return {" ".join(words)}
    found = set()
    for start in range(len(words) - size + 1):
        found.add(" ".join(words[start : start + size]))
    return found


def base_hash(text):
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % PRIME


class MinHasher:
    def __init__(self, perms=64, seed=1):
        rng = random.Random(seed)
        self.perms = perms
        self.mults = []
        self.adds = []
        for _ in range(perms):
            self.mults.append(rng.randrange(1, PRIME))
            self.adds.append(rng.randrange(0, PRIME))

    def signature(self, shingle_set):
        if len(shingle_set) == 0:
            return tuple([MAX_HASH] * self.perms)
        bases = []
        for item in shingle_set:
            bases.append(base_hash(item))
        sig = []
        for index in range(self.perms):
            low = MAX_HASH
            mult = self.mults[index]
            add = self.adds[index]
            for value in bases:
                mixed = (mult * value + add) % PRIME
                if mixed < low:
                    low = mixed
            sig.append(low)
        return tuple(sig)


def estimate(sig_a, sig_b):
    same = 0
    for left, right in zip(sig_a, sig_b, strict=True):
        if left == right:
            same += 1
    return same / len(sig_a)


def jaccard(set_a, set_b):
    if len(set_a) == 0 and len(set_b) == 0:
        return 1.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return len(set_a & set_b) / union


class LshIndex:
    def __init__(self, bands=32, rows=2):
        self.bands = bands
        self.rows = rows
        self.tables = []
        for _ in range(bands):
            self.tables.append({})

    def add(self, key, sig):
        for band in range(self.bands):
            part = band_part(sig, band, self.rows)
            self.tables[band].setdefault(part, []).append(key)

    def candidates(self, sig):
        found = set()
        for band in range(self.bands):
            part = band_part(sig, band, self.rows)
            for key in self.tables[band].get(part, []):
                found.add(key)
        return found


def band_part(sig, band, rows):
    start = band * rows
    return sig[start : start + rows]
