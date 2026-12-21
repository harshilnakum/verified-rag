import re
from dataclasses import dataclass, field

CITATION_ID = r"[A-Za-z0-9_.:-]+"
CITATION = re.compile(r"\[(" + CITATION_ID + r"(?:\s*,\s*" + CITATION_ID + r")*)\]")
LEADING_TAG = re.compile(
    r"^\s*\[(?:" + CITATION_ID + r"(?:\s*,\s*" + CITATION_ID + r")*)\]"
)
BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
SPACE_BEFORE_MARK = re.compile(r"\s+([.,;:!?])")
CLOSERS = "\"')"
SENTENCE_MARKS = ".!?"
STARTERS = "\"'(["
NO_CITATION = "NO_CITATION"
INVALID_CITATION = "INVALID_CITATION"
ABBREVIATIONS = (
    "mr",
    "mrs",
    "ms",
    "dr",
    "inc",
    "ltd",
    "corp",
    "co",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "approx",
    "fig",
    "u.s",
    "st",
)


@dataclass
class Claim:
    index: int
    text: str
    chunk_ids: list = field(default_factory=list)
    invalid_ids: list = field(default_factory=list)
    reason: str = ""

    @property
    def checkable(self):
        return self.reason == ""


def extract_claims(draft_text, valid_ids):
    valid = set(valid_ids)
    claims = []
    for sentence in split_sentences(draft_text):
        claim = make_claim(len(claims) + 1, sentence, valid)
        if claim is not None:
            claims.append(claim)
    return claims


def make_claim(index, sentence, valid):
    cited = read_ids(sentence)
    text = CITATION.sub("", sentence)
    text = " ".join(text.split())
    text = SPACE_BEFORE_MARK.sub(r"\1", text)
    if re.search(r"[A-Za-z0-9]", text) is None:
        return None
    claim = Claim(index, text)
    for chunk_id in cited:
        if chunk_id in valid:
            claim.chunk_ids.append(chunk_id)
        else:
            claim.invalid_ids.append(chunk_id)
    if len(cited) == 0:
        claim.reason = NO_CITATION
    elif len(claim.chunk_ids) == 0:
        claim.reason = INVALID_CITATION
    return claim


def read_ids(sentence):
    ids = []
    for match in CITATION.finditer(sentence):
        for part in match.group(1).split(","):
            chunk_id = part.strip()
            if chunk_id not in ids:
                ids.append(chunk_id)
    return ids


def strip_invalid_tags(text, valid_ids):
    valid = set(valid_ids)
    pieces = []
    last = 0
    for match in CITATION.finditer(text):
        pieces.append(text[last : match.start()])
        pieces.append(keep_valid_ids(match.group(1), valid))
        last = match.end()
    pieces.append(text[last:])
    return re.sub(r"[ \t]{2,}", " ", "".join(pieces))


def keep_valid_ids(group, valid):
    kept = []
    for part in group.split(","):
        chunk_id = part.strip()
        if chunk_id in valid:
            kept.append(chunk_id)
    if len(kept) == 0:
        return ""
    return "[" + ", ".join(kept) + "]"


def split_sentences(text):
    sentences = []
    for line in text.split("\n"):
        line = BULLET.sub("", line).strip()
        if line != "":
            sentences.extend(split_line(line))
    return sentences


def split_line(line):
    sentences = []
    start = 0
    i = 0
    while i < len(line):
        if line[i] in SENTENCE_MARKS:
            end = boundary_end(line, i)
            if end > 0:
                sentences.append(line[start:end].strip())
                start = end
                i = end
                continue
        i += 1
    rest = line[start:].strip()
    if rest != "":
        sentences.append(rest)
    return sentences


def boundary_end(line, mark_at):
    if line[mark_at] == "." and is_abbreviation(line, mark_at):
        return 0
    end = mark_at + 1
    while end < len(line) and line[end] in CLOSERS:
        end += 1
    end = skip_tags(line, end)
    if end == len(line):
        return end
    if line[end].isspace() is False:
        return 0
    after = end
    while after < len(line) and line[after].isspace():
        after += 1
    if after == len(line):
        return end
    if starts_sentence(line, after):
        return end
    return 0


def skip_tags(line, at):
    while True:
        match = LEADING_TAG.match(line[at:])
        if match is None:
            return at
        at += match.end()


def starts_sentence(line, at):
    char = line[at]
    if char.isupper() or char.isdigit() or char in STARTERS:
        return True
    return False


def is_abbreviation(line, mark_at):
    start = mark_at
    while start > 0 and (line[start - 1].isalpha() or line[start - 1] == "."):
        start -= 1
    word = line[start:mark_at].lower()
    if word in ABBREVIATIONS:
        return True
    if len(word) == 1 and line[start].isupper():
        return True
    return False
