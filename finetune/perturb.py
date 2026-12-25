import re

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")\b")
CAPITALIZED = re.compile(r"\b[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})*\b")
NEGATIONS = [
    (" is not ", " is "),
    (" are not ", " are "),
    (" cannot ", " can "),
    (" is never ", " is always "),
    (" are never ", " are always "),
    (" must ", " may "),
]
EXTRA_DETAILS = [
    "and the same rule applies in every region",
    "and customers are told by email before it happens",
    "and this has been the rule since the company started",
    "and a manager must approve each case by hand",
    "and the limit is checked once a week",
    "and it is free of any extra fee",
]
STEPS = [-10, -5, -3, -2, -1, 1, 2, 3, 5, 10, 15, 20]
MIN_UNRELATED_WORDS = 6
SENTENCE_BREAK = ".!?:#"
MAX_OVERLAP = 0.2


def change_number(sentence, rng):
    found = list(NUMBER.finditer(sentence))
    if len(found) == 0:
        return None
    pick = found[rng.randrange(len(found))]
    old = pick.group(0)
    new = other_number(old, rng)
    if new is None:
        return None
    text = sentence[: pick.start()] + new + sentence[pick.end() :]
    return text, "The passage says " + old + ", not " + new + "."


def other_number(old, rng):
    plain = old.replace(",", "")
    if "." in plain:
        digits = len(plain.split(".")[1])
        value = float(plain)
        step = rng.choice(STEPS) / 10
        value = value + step
        if value <= 0:
            return None
        return format(value, "." + str(digits) + "f")
    value = int(plain)
    for _ in range(10):
        new = value + rng.choice(STEPS)
        if new > 0 and new != value:
            return write_like(old, new)
    return None


def write_like(old, new):
    if "," in old:
        return format(new, ",")
    return str(new)


def change_date(sentence, rng):
    year = YEAR.search(sentence)
    month = MONTH.search(sentence)
    options = []
    if year is not None:
        options.append("year")
    if month is not None:
        options.append("month")
    if len(options) == 0:
        return None
    choice = options[rng.randrange(len(options))]
    if choice == "year":
        old = year.group(0)
        new = str(int(old) + rng.choice([-3, -2, -1, 1, 2, 3]))
        text = sentence[: year.start()] + new + sentence[year.end() :]
        return text, "The passage gives the year " + old + ", not " + new + "."
    old = month.group(0)
    others = []
    for name in MONTHS:
        if name != old:
            others.append(name)
    new = others[rng.randrange(len(others))]
    text = sentence[: month.start()] + new + sentence[month.end() :]
    return text, "The passage says " + old + ", not " + new + "."


def starts_sentence(text, start):
    before = text[:start].rstrip(" \t")
    if before == "":
        return True
    return before[-1] in SENTENCE_BREAK or before[-1] == "\n"


def previous_word(text, start):
    parts = text[:start].split()
    if len(parts) == 0:
        return ""
    return parts[-1].lower()


def change_entity(sentence, pool, rng):
    contexts = None
    if isinstance(pool, dict):
        contexts = pool
        pool = sorted(pool)
    known = set(pool)
    found = []
    for match in CAPITALIZED.finditer(sentence):
        if starts_sentence(sentence, match.start()):
            continue
        if match.group(0) in known:
            found.append(match)
    if len(found) == 0:
        return None
    pick = found[rng.randrange(len(found))]
    old = pick.group(0)
    before = previous_word(sentence, pick.start())
    others = []
    for name in pool:
        if name == old or name in sentence:
            continue
        if contexts is not None and before not in contexts[name]:
            continue
        others.append(name)
    if len(others) == 0:
        return None
    new = others[rng.randrange(len(others))]
    text = sentence[: pick.start()] + new + sentence[pick.end() :]
    return text, "The passage names " + old + ", not " + new + "."


def flip_negation(sentence, rng):
    options = []
    for old, new in NEGATIONS:
        if old in sentence:
            options.append((old, new))
    if len(options) == 0:
        return None
    old, new = options[rng.randrange(len(options))]
    text = sentence.replace(old, new, 1)
    return text, "The passage says the opposite."


def add_detail(sentence, rng):
    body = sentence.rstrip()
    ending = ""
    if body.endswith((".", "!", "?")):
        ending = body[-1]
        body = body[:-1]
    extra = EXTRA_DETAILS[rng.randrange(len(EXTRA_DETAILS))]
    return body + ", " + extra + ending, "The passage does not say that."


def unrelated(sentences, passage_text, rng):
    pool = list(sentences)
    rng.shuffle(pool)
    for sentence in pool:
        if len(sentence.split()) < MIN_UNRELATED_WORDS:
            continue
        if word_overlap(sentence, passage_text) < MAX_OVERLAP:
            return sentence, "The passage does not cover this."
    return None


def word_overlap(sentence, passage_text):
    left = set(sentence.lower().split())
    right = set(passage_text.lower().split())
    if len(left) == 0:
        return 0.0
    return len(left & right) / len(left)


def contradict(sentence, pool, rng):
    makers = ["number", "date", "entity", "negation"]
    rng.shuffle(makers)
    for name in makers:
        found = None
        if name == "number":
            found = change_number(sentence, rng)
        elif name == "date":
            found = change_date(sentence, rng)
        elif name == "entity":
            found = change_entity(sentence, pool, rng)
        else:
            found = flip_negation(sentence, rng)
        if found is not None and found[0] != sentence:
            return found
    return None


def entity_contexts(texts, min_count=1):
    counts = {}
    before = {}
    for text in texts:
        for match in CAPITALIZED.finditer(text):
            if starts_sentence(text, match.start()):
                continue
            name = match.group(0)
            counts[name] = counts.get(name, 0) + 1
            before.setdefault(name, set()).add(previous_word(text, match.start()))
    contexts = {}
    for name in sorted(counts):
        if counts[name] >= min_count:
            contexts[name] = before[name]
    return contexts


def entity_pool(texts, min_count=1):
    return sorted(entity_contexts(texts, min_count))
