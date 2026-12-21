# 0009: Reranker, refusal threshold and the retrieval eval harness

## Decision

After hybrid search, the top 20 fused chunks go to a cross-encoder, `BAAI/bge-reranker-v2-m3` in its int8 ONNX build (0.57 GB), run through fastembed on CPU. The model outputs a logit, and a sigmoid turns it into a score from 0 to 1. Chunks are sorted by that score, with the chunk id as a tie-break. The best 6 chunks with a score of at least 0.20 are kept. If none reaches 0.20, retrieval returns `REFUSED_NO_EVIDENCE` and no answer is drafted. A question with no candidates at all, such as a blank question or an empty tenant, is refused the same way.

The reranker reads the section path and the chunk text together, the same text that was embedded.

The eval harness is a package at `evals/`. Questions are JSON lines with an id, the question, a kind (`single_hop`, `multi_hop` or `unanswerable`) and a list of evidence phrases. A retrieved chunk is correct when its text contains the phrase, ignoring case and spacing. A multi-hop question counts as found only when every phrase is covered by the top 5 chunks. Unanswerable questions have no phrases. The runner loads a document folder into a tenant, runs three configs (dense only, hybrid, hybrid plus rerank) and prints recall@5 by kind, refusal accuracy and the false refusal rate as a Markdown table. The loader checks that every evidence phrase exists in the corpus before anything runs.

## Why

The int8 build keeps the model named in the spec and fits in 8 GB of RAM, so CI and a laptop can both run it. A sigmoid makes the 0.20 threshold mean a probability-like score, the same scale as the spec. Refusing before drafting saves the draft and verification calls and gives a clear "not in the documents" answer.

Evidence phrases do not depend on chunk ids or chunk sizes, so labels survive changes to the chunker. A dense-only config is the baseline that hybrid and rerank must beat.

## Options considered

- MiniLM or bge-reranker-base. Smaller or similar, but the first is weaker on technical text and both would need the threshold tuned again.
- Labels by chunk id or by file and section. Ids change with the chunker, and sections are too coarse.

## Downside

The 0.20 threshold comes from the spec and is not tuned. A real-model test checks only that a clearly relevant passage scores at least 0.20 and an unrelated one scores below it. The shipped corpus has 7 short invented documents and 18 questions. It is a smoke test of the harness, and its numbers do not go in the README. The 180-question benchmark on a real corpus comes later. The int8 model is slower than MiniLM, and it has not been timed yet. The reranker sees at most 20 chunks, so a chunk outside the fused top 20 is lost. A cross-encoder truncates long chunks.
