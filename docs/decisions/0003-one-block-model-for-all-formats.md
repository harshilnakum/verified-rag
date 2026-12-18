# 0003: One block model for every input format

## Decision

Each parser turns its format into a list of blocks. A block is either a heading with a level or a piece of text. The chunker reads only blocks and never sees Markdown or HTML.

## Why

Adding a format then means writing one parser and nothing else. The chunker has one set of tests that covers every format. Markdown and HTML use only the Python standard library, so there is no new dependency to audit.

## Options considered

- A parser library for each format. More features, but more dependencies and each library has its own output shape.
- Chunk directly inside each parser. Fewer types, but the splitting rules would be copied once per format.

## Downside

Structure that is not a heading is flattened to text. HTML tables and preformatted blocks lose their layout, and Markdown setext headings are not read. Tables get their own handling when PDF parsing is added.
