import argparse
import json
import re
import sys
from pathlib import Path

FRONT_MATTER = re.compile(r"\A---\n.*?\n---[ \t]*\n", re.S)
TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.M)
COMMENT = re.compile(r"<!--.*?-->", re.S)
GLOSSARY = re.compile(r'\{\{<\s*glossary_tooltip[^>]*?text="([^"]+)"[^>]*>\}\}')
SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.S)
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
REFERENCE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
BOLD = re.compile(r"(\*\*|__)(.+?)\1")
BULLET = re.compile(r"^(\s*)(?:[*+-]|\d+\.)\s+(.*)$")
BLANKS = re.compile(r"\n{3,}")
SENTENCE_END = (".", "!", "?", ":", ";")
MIN_WORDS = 200
ITEM_MARK = "\x00"
LICENSE = "CC BY 4.0"


class PrepareError(ValueError):
    pass


def read_title(text):
    match = FRONT_MATTER.match(text)
    if match is None:
        return "", text
    found = TITLE.search(match.group(0))
    title = ""
    if found is not None:
        title = found.group(1).strip("\"'")
    return title, text[match.end() :]


def clean_lines(text):
    kept = []
    fence = ""
    for line in text.split("\n"):
        stripped = line.strip()
        if fence != "":
            if stripped.startswith(fence):
                fence = ""
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            continue
        if stripped.startswith("|"):
            continue
        kept.append(fix_bullet(line))
    return "\n".join(kept)


def fix_bullet(line):
    match = BULLET.match(line)
    if match is None:
        return line
    body = match.group(2).rstrip()
    if body == "":
        return ""
    return ITEM_MARK + body


def join_wrapped(text):
    lines = []
    current = []
    is_item = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped == "":
            flush(lines, current, is_item)
            current = []
            is_item = False
            lines.append("")
        elif stripped.startswith("#"):
            flush(lines, current, is_item)
            current = []
            is_item = False
            lines.append(stripped)
        elif stripped.startswith(ITEM_MARK):
            flush(lines, current, is_item)
            current = [stripped[len(ITEM_MARK) :]]
            is_item = True
        else:
            current.append(stripped)
    flush(lines, current, is_item)
    return "\n".join(lines)


def flush(lines, current, is_item):
    if len(current) == 0:
        return
    text = " ".join(current)
    if is_item and not text.endswith(SENTENCE_END):
        text = text + "."
    lines.append(text)


def clean_markdown(text):
    title, body = read_title(text)
    body = COMMENT.sub("", body)
    body = GLOSSARY.sub(r"\1", body)
    body = SHORTCODE.sub("", body)
    body = clean_lines(body)
    body = IMAGE.sub("", body)
    body = LINK.sub(r"\1", body)
    body = REFERENCE.sub(r"\1", body)
    body = HTML_TAG.sub("", body)
    body = BOLD.sub(r"\2", body)
    body = join_wrapped(body)
    body = BLANKS.sub("\n\n", body).strip()
    if title != "":
        body = "# " + title + "\n\n" + body
    return body + "\n"


def count_words(text):
    return len(text.split())


def output_name(path, root):
    parts = list(path.relative_to(root).with_suffix("").parts)
    return "-".join(parts) + ".md"


def prepare_folder(src, out, min_words=MIN_WORDS):
    root = Path(src)
    if not root.is_dir():
        raise PrepareError("not a folder: " + str(src))
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    skipped = []
    for path in sorted(root.rglob("*.md")):
        if path.name.startswith("_"):
            continue
        cleaned = clean_markdown(path.read_text(encoding="utf-8"))
        words = count_words(cleaned)
        relative = str(path.relative_to(root))
        if words < min_words:
            skipped.append(relative)
            continue
        name = output_name(path, root)
        (out_dir / name).write_text(cleaned, encoding="utf-8")
        kept.append({"source": relative, "output": name, "words": words})
    return kept, skipped


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="prepare_docs")
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--origin", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        kept, skipped = prepare_folder(args.src, args.out, args.min_words)
    except (OSError, PrepareError) as error:
        print(error, file=sys.stderr)
        return 2
    if args.manifest is not None:
        data = {
            "origin": args.origin,
            "revision": args.revision,
            "license": LICENSE,
            "min_words": args.min_words,
            "pages": kept,
        }
        with open(args.manifest, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
    total = 0
    for item in kept:
        total += item["words"]
    print(
        "kept "
        + str(len(kept))
        + " pages, "
        + str(total)
        + " words, skipped "
        + str(len(skipped))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
