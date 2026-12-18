# 0002: Chunk by heading with a word cap

## Decision

Split a document at headings first. Inside a section, pack paragraphs together up to 300 words. A paragraph over the cap splits at lines, then sentences, then word windows. Each chunk keeps its heading path.

## Why

A chunk that stays inside one section stays on one topic. The heading path lets an answer cite the section it came from. Packing small paragraphs avoids many tiny chunks that carry little meaning. The cap keeps a chunk within what the embedding model reads well.

## Options considered

- Fixed windows with overlap. Simplest, but it cuts sentences and tables in half and ignores structure.
- Sentence groups up to a cap. Never cuts a sentence, but loses the heading path unless it is added separately.

## Downside

The 300 word cap is a starting value and is not tuned on data yet. There is no overlap between chunks, so a fact that sits on a boundary can be split. A split tail can be small. Tuning comes from the evaluation set.
