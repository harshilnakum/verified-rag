# 0013: verifier training data, leakage check and group split

## Decision

The verifier is fine-tuned on examples with the same prompt the running verifier uses. `finetune/example.py` builds each training message with `verified_rag.verify.SYSTEM_PROMPT` and `build_prompt`, so training and serving cannot drift apart. The answer is the JSON the verifier must return: a label (`SUPPORTED`, `UNSUPPORTED` or `CONTRADICTED`) and a short reason.

Examples come from three places:

- Synthetic pairs from our own documents. Each real sentence is a SUPPORTED claim. A CONTRADICTED claim is made by changing a number, a date, an entity or the negation. An UNSUPPORTED claim adds a detail the passage does not give, or uses a sentence from an unrelated document. Labels come from the rule that made the claim, so no teacher model is needed yet. Every example carries its gold chunk and up to two distractor chunks.
- ANLI, read from a local JSONL file: entailment is SUPPORTED, neutral is UNSUPPORTED, contradiction is CONTRADICTED.
- HaluEval QA, read from a local JSONL file: the right answer is SUPPORTED and the hallucinated answer is CONTRADICTED.

`finetune/build_dataset.py` runs these steps in order: build, remove exact and near duplicates, remove leaks, split by group, balance each split, write.

- Near duplicates use MinHash with LSH (64 permutations, 32 bands of 2 rows) on 3-word shingles of the claim, inside one label, with a Jaccard threshold of 0.85. Exact duplicates use the label plus the normalized claim words.
- The leakage check compares each example with the evaluation corpus and the evaluation questions. A passage leaks when 5-word shingles have containment of at least 0.8 or Jaccard of at least 0.5 against any evaluation chunk. A claim leaks when 3-word shingles reach containment 0.9 or Jaccard 0.7 against an evaluation sentence or question. The check uses an exact inverted index, not MinHash, so it cannot miss a copy by chance.
- The group of an example is its source chunk (or the row for public data). Whole groups go to train, val or test, so the same passage never appears on both sides of a split. The assignment is seeded and deterministic.
- After the split, each split is balanced to the same number of examples per label and capped at its size divided by 3. The default sizes are 4000, 500 and 500, so a full run gives 3999, 498 and 498.
- `stats.json` records the counts before cleaning, the duplicates and leaks removed (with the leak kinds), and the label and source counts per split.

## Why

A verifier score is only believable if the test examples were never seen in training, even in a reworded form. Splitting by group stops one passage from feeding both sides. The leakage check against the evaluation corpus protects the later end-to-end numbers. An exact index is cheap for a corpus this size, so there is no reason to accept a probabilistic check there.

## Options considered

- Random split by example: simpler, but sentences from one chunk would land in train and test.
- A teacher model to label pairs: better label quality, but needs a paid or rate-limited API and a way to check its answers. It stays a later option.
- MinHash for the leakage check too: faster for huge corpora, but it can miss near copies, and the corpus here is small.
- Balance before the split: leaves the split labels uneven, because whole groups move together. Balancing each split after the split keeps the labels equal.

## Weak spots

- Nothing was trained or measured. The public datasets could not be downloaded in the build environment, so the converters were only tested on small hand-made files.
- Rule-based pairs are easier than real model hallucinations. A model that does well on them may still miss a subtle error.
- HaluEval hallucinated answers are only "wrong" in a loose sense, so the CONTRADICTED label there is noisy.
- The entity swap uses entities found in our own documents, and the reasons are templates, so the verifier may learn the template wording.
- The leakage check catches copies and close rewrites. A paraphrase that shares few words with the evaluation text passes.
- Balancing and capping throw away data from the larger classes.
- RAGTruth is not converted yet.
