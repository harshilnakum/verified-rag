import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Block:
    kind: str
    level: int
    text: str
    page: int = 0


def parse_document(text, fmt):
    if fmt == "markdown":
        return parse_markdown(text)
    if fmt == "html":
        return parse_html(text)
    raise ValueError("unknown format: " + str(fmt))


def parse_html(text):
    parser = HtmlBlocks()
    parser.feed(text)
    parser.close()
    parser.flush_text()
    return parser.blocks


def parse_markdown(text):
    blocks = []
    paragraph = []
    fence = ""
    for line in text.splitlines():
        if fence != "":
            paragraph.append(line)
            if line.strip().startswith(fence):
                add_text_block(blocks, paragraph)
                paragraph = []
                fence = ""
            continue
        marker = fence_marker(line)
        if marker != "":
            add_text_block(blocks, paragraph)
            paragraph = [line]
            fence = marker
            continue
        match = HEADING_PATTERN.match(line)
        if match is not None:
            add_text_block(blocks, paragraph)
            paragraph = []
            add_heading_block(blocks, match)
            continue
        if line.strip() == "":
            add_text_block(blocks, paragraph)
            paragraph = []
            continue
        paragraph.append(line)
    add_text_block(blocks, paragraph)
    return blocks


class HtmlBlocks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.parts = []
        self.skip_depth = 0
        self.heading_level = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        level = heading_level_of(tag)
        if level > 0:
            self.flush_text()
            self.heading_level = level
            return
        if tag in BREAK_TAGS:
            self.flush_text()

    def handle_endtag(self, tag):
        if tag in SKIPPED_TAGS:
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        level = heading_level_of(tag)
        if level > 0 and level == self.heading_level:
            self.finish_heading(level)
            return
        if tag in BREAK_TAGS:
            self.flush_text()

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        self.parts.append(data)

    def finish_heading(self, level):
        title = collapse_spaces("".join(self.parts))
        self.parts = []
        self.heading_level = 0
        if title == "":
            return
        self.blocks.append(Block("heading", level, title))

    def flush_text(self):
        if self.heading_level > 0:
            self.parts.append(" ")
            return
        text = collapse_spaces("".join(self.parts))
        self.parts = []
        if text == "":
            return
        self.blocks.append(Block("text", 0, text))


def detect_format(path):
    suffix = Path(path).suffix.lower()
    if suffix in MARKDOWN_SUFFIXES:
        return "markdown"
    if suffix in HTML_SUFFIXES:
        return "html"
    if suffix == ".pdf":
        return "pdf"
    raise ValueError("cannot tell format of: " + str(path))


def add_heading_block(blocks, match):
    title = match.group(2).strip()
    if title == "":
        return
    level = len(match.group(1))
    blocks.append(Block("heading", level, title))


def add_text_block(blocks, lines):
    text = "\n".join(lines).strip()
    if text == "":
        return
    blocks.append(Block("text", 0, text))


def fence_marker(line):
    stripped = line.lstrip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return ""


def heading_level_of(tag):
    if len(tag) != 2:
        return 0
    if tag[0] != "h":
        return 0
    if tag[1] not in "123456":
        return 0
    return int(tag[1])


def collapse_spaces(text):
    return " ".join(text.split())


HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SKIPPED_TAGS = {
    "script",
    "style",
    "noscript",
    "head",
    "template",
    "svg",
}
BREAK_TAGS = {
    "p",
    "div",
    "li",
    "ul",
    "ol",
    "br",
    "tr",
    "table",
    "section",
    "article",
    "pre",
    "blockquote",
    "header",
    "footer",
    "main",
    "td",
    "th",
    "dt",
    "dd",
    "hr",
    "figure",
    "figcaption",
    "nav",
}
MARKDOWN_SUFFIXES = {".md", ".markdown"}
HTML_SUFFIXES = {".html", ".htm"}
