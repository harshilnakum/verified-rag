import random
from pathlib import Path

from finetune.example import Example, Passage
from finetune.perturb import add_detail, contradict, entity_contexts, unrelated
from verified_rag.chunk import chunk_file
from verified_rag.claims import split_sentences

SUFFIXES = (".md", ".markdown", ".html", ".htm")
MIN_CHUNK_WORDS = 15
MIN_SENTENCE_WORDS = 6
MIN_ENTITY_COUNT = 3
ENDINGS = (".", "!", "?")
DISTRACTORS = 2
SOURCE = "synthetic"


def load_chunks(folder):
    docs = {}
    paths = sorted(Path(folder).rglob("*"))
    for path in paths:
        if path.suffix.lower() not in SUFFIXES:
            continue
        docs[path.stem] = chunk_file(path)
    return docs


def make_examples(folder, seed, per_sentence=3):
    rng = random.Random(seed)
    docs = load_chunks(folder)
    pool = collect_pool(docs)
    every = collect_sentences(docs)
    examples = []
    for stem in sorted(docs):
        chunks = docs[stem]
        for chunk in chunks:
            if chunk.word_count < MIN_CHUNK_WORDS:
                continue
            passages = make_passages(stem, chunks, chunk, rng)
            group = stem + "_c" + str(chunk.position).zfill(2)
            for sentence in good_sentences(chunk.text):
                made = from_sentence(sentence, passages, pool, every, rng)
                examples.extend(label_all(made, group, len(examples), per_sentence))
    return examples


def collect_pool(docs):
    texts = []
    for stem in docs:
        for chunk in docs[stem]:
            texts.append(chunk.text)
    return entity_contexts(texts, MIN_ENTITY_COUNT)


def collect_sentences(docs):
    found = []
    for stem in sorted(docs):
        for chunk in docs[stem]:
            found.extend(good_sentences(chunk.text))
    return found


def good_sentences(text):
    kept = []
    for sentence in split_sentences(text):
        if len(sentence.split()) < MIN_SENTENCE_WORDS:
            continue
        if not sentence.endswith(ENDINGS):
            continue
        kept.append(sentence)
    return kept


def make_passages(stem, chunks, gold, rng):
    others = []
    for chunk in chunks:
        if chunk.position != gold.position and chunk.word_count >= MIN_CHUNK_WORDS:
            others.append(chunk)
    rng.shuffle(others)
    picked = [gold] + others[:DISTRACTORS]
    rng.shuffle(picked)
    passages = []
    for chunk in picked:
        passages.append(
            Passage(
                chunk_id=stem + "_c" + str(chunk.position).zfill(2),
                filename=stem + ".md",
                section_path=" > ".join(chunk.heading_path),
                content=chunk.text,
            )
        )
    return passages


def from_sentence(sentence, passages, pool, every, rng):
    made = [("SUPPORTED", sentence, "The passage states it.")]
    changed = contradict(sentence, pool, rng)
    if changed is not None:
        made.append(("CONTRADICTED", changed[0], changed[1]))
    if rng.randrange(2) == 0:
        extra = add_detail(sentence, rng)
        made.append(("UNSUPPORTED", extra[0], extra[1]))
    else:
        contents = []
        for passage in passages:
            contents.append(passage.content)
        text = " ".join(contents)
        other = unrelated(every, text, rng)
        if other is not None:
            made.append(("UNSUPPORTED", other[0], other[1]))
    return made, passages


def label_all(made, group, start, per_sentence):
    items, passages = made
    out = []
    for label, claim, reason in items[:per_sentence]:
        number = start + len(out) + 1
        out.append(
            Example(
                example_id=SOURCE + "-" + str(number).zfill(6),
                source=SOURCE,
                group=group,
                label=label,
                claim=claim,
                reason=reason,
                passages=passages,
            )
        )
    return out
