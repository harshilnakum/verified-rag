import re
from dataclasses import dataclass
from pathlib import Path

from verified_rag.parse import detect_format, parse_document
from verified_rag.pdf import parse_pdf

DEFAULT_MAX_WORDS = 300


@dataclass
class Chunk:
    source: str
    position: int
    heading_path: tuple
    text: str
    word_count: int
    page_number: int = 0
    is_table: bool = False

    def with_path(self):
        if len(self.heading_path) == 0:
            return self.text
        title = " > ".join(self.heading_path)
        return title + "\n\n" + self.text


def chunk_file(path, max_words=DEFAULT_MAX_WORDS):
    fmt = detect_format(path)
    if fmt == "pdf":
        blocks = parse_pdf(path)
        return chunk_blocks(blocks, str(path), max_words)
    text = Path(path).read_text(encoding="utf-8")
    return chunk_document(text, fmt, str(path), max_words)


def chunk_document(text, fmt, source, max_words=DEFAULT_MAX_WORDS):
    blocks = parse_document(text, fmt)
    return chunk_blocks(blocks, source, max_words)


def chunk_blocks(blocks, source, max_words=DEFAULT_MAX_WORDS):
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    chunks = []
    path = []
    paragraphs = []
    page = 0
    for block in blocks:
        titles = path_titles(path)
        if block.kind == "heading":
            add_section(chunks, source, titles, paragraphs, max_words, page)
            paragraphs = []
            update_path(path, block)
            continue
        if block.kind == "table":
            add_section(chunks, source, titles, paragraphs, max_words, page)
            paragraphs = []
            add_table(chunks, source, titles, block)
            continue
        if len(paragraphs) > 0 and block.page != page:
            add_section(chunks, source, titles, paragraphs, max_words, page)
            paragraphs = []
        if len(paragraphs) == 0:
            page = block.page
        paragraphs.append(block.text)
    titles = path_titles(path)
    add_section(chunks, source, titles, paragraphs, max_words, page)
    return chunks


def add_section(chunks, source, titles, paragraphs, max_words, page):
    pieces = pack_paragraphs(paragraphs, max_words)
    for text in pieces:
        chunk = Chunk(
            source=source,
            position=len(chunks),
            heading_path=tuple(titles),
            text=text,
            word_count=count_words(text),
            page_number=page,
        )
        chunks.append(chunk)


def add_table(chunks, source, titles, block):
    chunk = Chunk(
        source=source,
        position=len(chunks),
        heading_path=tuple(titles),
        text=block.text,
        word_count=count_words(block.text),
        page_number=block.page,
        is_table=True,
    )
    chunks.append(chunk)


def pack_paragraphs(paragraphs, max_words):
    pieces = []
    current = []
    current_words = 0
    for paragraph in paragraphs:
        size = count_words(paragraph)
        if size > max_words:
            if len(current) > 0:
                pieces.append("\n\n".join(current))
                current = []
                current_words = 0
            for part in split_long(paragraph, max_words):
                pieces.append(part)
            continue
        if current_words + size > max_words:
            pieces.append("\n\n".join(current))
            current = []
            current_words = 0
        current.append(paragraph)
        current_words += size
    if len(current) > 0:
        pieces.append("\n\n".join(current))
    return pieces


def split_long(paragraph, max_words):
    atoms = long_atoms(paragraph, max_words)
    parts = []
    current = ""
    current_words = 0
    for separator, text in atoms:
        size = count_words(text)
        if current != "" and current_words + size > max_words:
            parts.append(current)
            current = ""
            current_words = 0
            separator = ""
        current += separator + text
        current_words += size
    if current != "":
        parts.append(current)
    return parts


def long_atoms(paragraph, max_words):
    atoms = []
    for line in paragraph.split("\n"):
        if line.strip() == "":
            continue
        first_piece = True
        for piece in break_line(line, max_words):
            separator = " "
            if first_piece:
                separator = "\n"
            if len(atoms) == 0:
                separator = ""
            atoms.append((separator, piece))
            first_piece = False
    return atoms


def break_line(line, max_words):
    pieces = []
    for sentence in SENTENCE_BREAK.split(line.strip()):
        if count_words(sentence) <= max_words:
            pieces.append(sentence)
            continue
        words = sentence.split()
        for start in range(0, len(words), max_words):
            window = words[start : start + max_words]
            pieces.append(" ".join(window))
    return pieces


def update_path(path, block):
    while len(path) > 0 and path[-1][0] >= block.level:
        path.pop()
    path.append((block.level, block.text))


def path_titles(path):
    titles = []
    for item in path:
        titles.append(item[1])
    return titles


def count_words(text):
    return len(text.split())


SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
