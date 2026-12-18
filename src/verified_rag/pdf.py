import io
from collections import Counter
from dataclasses import dataclass

import pdfplumber

from verified_rag.parse import Block


@dataclass
class Item:
    kind: str
    page: int
    top: float
    bottom: float
    size: float
    text: str


def parse_pdf(source):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    else:
        source = str(source)
    pages = []
    with pdfplumber.open(source) as pdf:
        number = 0
        for page in pdf.pages:
            number += 1
            pages.append(read_page(page, number))
    body_size = find_body_size(pages)
    levels = find_heading_levels(pages, body_size)
    blocks = []
    for items in pages:
        add_page_blocks(blocks, items, body_size, levels)
    return blocks


def read_page(page, number):
    items = []
    rest = page
    for table in page.find_tables():
        text = table_to_markdown(table.extract())
        if text == "":
            continue
        box = table.bbox
        items.append(Item("table", number, box[1], box[3], 0.0, text))
        rest = rest.outside_bbox(box)
    for line in rest.extract_text_lines():
        size = biggest_size(line["chars"])
        item = Item("line", number, line["top"], line["bottom"], size, line["text"])
        items.append(item)
    items.sort(key=item_top)
    return items


def item_top(item):
    return item.top


def biggest_size(chars):
    best = 0.0
    for char in chars:
        if char["size"] > best:
            best = char["size"]
    return round(best, 1)


def table_to_markdown(rows):
    cleaned = []
    width = 0
    for row in rows:
        cells = []
        for cell in row:
            cells.append(clean_cell(cell))
        if "".join(cells) == "":
            continue
        cleaned.append(cells)
        if len(cells) > width:
            width = len(cells)
    if len(cleaned) < 2:
        return ""
    lines = []
    for cells in cleaned:
        while len(cells) < width:
            cells.append("")
        lines.append("| " + " | ".join(cells) + " |")
    divider = "| " + " | ".join(["---"] * width) + " |"
    lines.insert(1, divider)
    return "\n".join(lines)


def clean_cell(cell):
    if cell is None:
        return ""
    text = " ".join(str(cell).split())
    return text.replace("|", "\\|")


def find_body_size(pages):
    weight = Counter()
    for items in pages:
        for item in items:
            if item.kind == "line":
                weight[item.size] += len(item.text)
    if len(weight) == 0:
        return 0.0
    return weight.most_common(1)[0][0]


def find_heading_levels(pages, body_size):
    sizes = set()
    for items in pages:
        for item in items:
            if is_heading(item, body_size):
                sizes.add(item.size)
    levels = {}
    level = 1
    for size in sorted(sizes, reverse=True):
        levels[size] = min(level, MAX_LEVEL)
        level += 1
    return levels


def is_heading(item, body_size):
    if item.kind != "line" or body_size <= 0:
        return False
    if item.size < body_size * HEADING_RATIO:
        return False
    return len(item.text.split()) <= MAX_HEADING_WORDS


def add_page_blocks(blocks, items, body_size, levels):
    lines = []
    last_bottom = 0.0
    title = []
    title_size = 0.0
    page = 0
    for item in items:
        page = item.page
        if item.kind == "table":
            flush_title(blocks, title, title_size, levels, page)
            title = []
            flush_lines(blocks, lines, page)
            lines = []
            blocks.append(Block("table", 0, item.text, page))
            continue
        if is_heading(item, body_size):
            flush_lines(blocks, lines, page)
            lines = []
            if len(title) > 0 and item.size != title_size:
                flush_title(blocks, title, title_size, levels, page)
                title = []
            title.append(item.text)
            title_size = item.size
            last_bottom = item.bottom
            continue
        flush_title(blocks, title, title_size, levels, page)
        title = []
        height = item.bottom - item.top
        gap = item.top - last_bottom
        if len(lines) > 0 and gap > height * PARAGRAPH_GAP:
            flush_lines(blocks, lines, page)
            lines = []
        lines.append(item.text)
        last_bottom = item.bottom
    flush_title(blocks, title, title_size, levels, page)
    flush_lines(blocks, lines, page)


def flush_title(blocks, title, size, levels, page):
    if len(title) == 0:
        return
    text = " ".join(" ".join(title).split())
    blocks.append(Block("heading", levels[size], text, page))


def flush_lines(blocks, lines, page):
    if len(lines) == 0:
        return
    text = " ".join(" ".join(lines).split())
    blocks.append(Block("text", 0, text, page))


HEADING_RATIO = 1.15
MAX_HEADING_WORDS = 15
MAX_LEVEL = 6
PARAGRAPH_GAP = 0.8
