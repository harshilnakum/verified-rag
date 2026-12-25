# 0014: verifier pairs from real documentation, and dataset statistics

## Decision

The first real training set is built from 98 pages of the Kubernetes concepts documentation (CC BY 4.0). `finetune/prepare_docs.py` turns each markdown page into plain text: it drops front matter, shortcodes, code blocks, tables, images and link markup, joins hard-wrapped lines, and keeps list items on their own lines. Pages under a minimum word count are skipped. The cleaned pages go to `data/docs`, which is git-ignored. What is committed is `finetune/sources.json`: the origin repository, the commit, the licence and a list of the pages used. Anyone can rebuild the same set from that commit.

The synthetic builder keeps only complete sentences for claims (a sentence must end in `.`, `!` or `?`). Two rules keep the CONTRADICTED claims believable:

- An entity swap only touches a capitalized name that is not at the start of a sentence, is in the entity pool, and appears at least 3 times in the pages.
- The replacement must appear somewhere in the pages after the same previous word as the name it replaces. So "ship to Oslo" can become "ship to Bern", but not "ship to Pending".

`finetune/stats.py` reads `train.jsonl`, `val.jsonl` and `test.jsonl` and writes `docs/dataset_stats.md` and `.json`. It reports labels, sources, how each label was made, claim and passage lengths, the largest source documents, and two checks: groups shared between splits (must be 0) and claims shared between splits.

Result of `finetune.build_dataset` on these pages (seed 1): train 3999, val 498, test 498, each split with one third per label, 0 leaks against the evaluation corpus.

## Why

The first run on raw pages gave fragments and nonsense swaps, because the cleaner left markup in and sentences were split on hard line breaks. Reading samples by eye found each problem. Each fix has a test, and the stats command makes the shape of the data visible in one file instead of in someone's memory.

A different domain from the evaluation corpus is also a plus here. The evaluation corpus is seven support documents, so a verifier trained on Kubernetes text cannot have seen them.

## Options considered

- Wikipedia or a news dump: more text, but the licence and the size are harder to track. Kubernetes pages are under one clear licence and one commit.
- Committing the cleaned pages: simpler to rebuild, but it puts about 160,000 words of someone else's text in the repo. A manifest with a commit is enough.
- A language model to write the contradictions: more natural pairs, but it needs paid or rate-limited calls and the results would be harder to reproduce. It stays a later option.
- Dropping entity swaps: removes the noisiest pair type, but then the verifier never sees a wrong-name claim.

## Weak spots

- The stats check finds 21 claims whose text appears in two splits. The passages differ and the groups are disjoint, but the same sentence appears in two pages. The leakage check only compares with the evaluation corpus, not train with test.
- Entity swaps are better but not clean. The pool still holds some capitalized common words (Pending, Success, Events), and a swap can put a status word where a kind belongs.
- Number changes also touch version numbers (1.27 became 1.17).
- UNSUPPORTED claims with an added detail use a few fixed phrases ("and it is free of any extra fee"). A verifier can learn the phrase instead of the meaning.
- All examples have source "synthetic". Nothing public (ANLI, HaluEval, RAGTruth) could be downloaded here, so the mix of sources is still untested.
- Nothing is trained yet. These numbers describe the data only.
