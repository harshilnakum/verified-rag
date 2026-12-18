# 0004: pdfplumber for PDFs, tables kept as one chunk

## Decision

PDFs are read with pdfplumber. Each PDF page gives text lines and tables. Tables are found by their ruled lines, written as Markdown pipe tables, and stored as one chunk each, however big they are. A table chunk is marked is_table and is never merged with the text around it.

Text lines become paragraphs by line gaps. A line is a heading when its font is at least 15 percent bigger than the main body font and it has 15 words or fewer. Bigger fonts get lower heading levels. Chunks carry the page number, and text chunks are cut at a page change so a citation points at one page.

## Why

A table cut in half loses its header row, so the numbers in the bottom half have no meaning. Keeping the table whole means the answer and its citation both see the header. The Markdown pipe format keeps columns aligned and models read it well.

Page numbers are what a user checks first when they verify a citation. Splitting at page changes costs a few smaller chunks and gives exact pages.

pdfplumber returns tables, fonts and positions in pure Python, with a permissive license.

## Options considered

- PyMuPDF. Faster, but the AGPL license is a problem for a public project.
- pypdf. Light, but no table detection and no font sizes.
- One sentence per table row. Embeds well but repeats headers and is long.

## Downside

Only tables with ruling lines are found. Tables without lines come out as plain text. The body font is the most common size by character count, so a document made mostly of big text can pick the wrong body size. Page headers, footers and page numbers are not removed yet. Hyphenated words at line ends are not joined. Two column layouts can read in the wrong order. A very large table makes one large chunk, which costs embedding quality and tokens.
