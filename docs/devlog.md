# Devlog

## Day 1, Dec 17

- Set up uv, ruff, pytest and CI with a pgvector service.
- Added a Docker Compose file for local Postgres with the vector extension.
- Wrote the schema: documents and chunks, a vector column, a keyword column, and indexes for both.
- Tests check that the schema can be applied twice, that a duplicate file is rejected within a tenant but allowed in another, that keyword and cosine search return the right chunk, and that deleting a document removes its chunks.
- Next: parse Markdown and HTML, then chunk.

## Day 2, Dec 17

- Parsed Markdown and HTML into heading blocks and text blocks.
- Fenced code stays whole. Scripts, styles and the page head are skipped in HTML.
- Chunked by heading with a 300 word cap. Each chunk keeps its heading path.
- Long paragraphs split at lines, then sentences, then word windows.
- A test checks that no word is lost or reordered at five different caps.
- Next: PDF parsing, tables as whole chunks, embeddings and the ingest endpoint.

## Day 3, Dec 19

- Added PDF parsing with pdfplumber. Fonts decide headings, line gaps decide paragraphs, ruled tables are read as rows.
- Tables are written as Markdown pipe tables and kept as one chunk, even above the word cap.
- Chunks now carry a page number and an is_table flag. Text chunks split at a page change.
- Tests build real PDFs with reportlab: headings, two heading sizes, wrapped lines, tables, page order and a blank file.
- Known gaps: no header or footer removal, no hyphen joining, tables without lines are text.
- Added local embeddings with fastembed and bge-small. Vectors are normalized and queries get the bge prefix.
- Added the store: one transaction per document, chunk ids from a hash, duplicate files found by tenant and checksum.
- Started a local Postgres with pgvector in the workspace, so the 8 schema tests and the new store tests ran for real. 95 tests pass.
- The real model could not be downloaded here. Its test runs in CI and caches the model.
- Next: the ingest endpoint that ties parse, chunk, embed and store together.
- Added the ingest pipeline: detect the type, skip duplicates, parse, chunk, embed with the heading path, store.
- Added the FastAPI app with POST /ingest and GET /health. The tenant comes from the X-Tenant-ID header.
- Tests cover Markdown, HTML and PDF uploads, duplicates, other tenants, empty files, bad UTF-8, broken PDFs, size limit and bad headers. 117 pass with the database, one model test is skipped locally.
- Next: dense search over the stored vectors, then BM25 and rank fusion.

## Day 4, Dec 20

- Added dense search over pgvector, filtered by tenant, ordered by cosine distance.
- Added keyword search on the tsvector column. Questions become OR queries, so one matching word is enough, and `ts_rank_cd` orders the results.
- Added weighted Reciprocal Rank Fusion with k 60, weights 0.6 dense and 0.4 keyword, stable tie-break by chunk id.
- 27 new tests cover the fusion maths, word forms, stop words, odd symbols in queries, limits, tables, page numbers and tenant isolation. 144 pass with the database.
- Checked the tests by breaking the code twice: using AND instead of OR fails 3 tests, removing the tenant filter fails 2.
- Next: the cross-encoder reranker, the 0.20 refusal threshold, the eval harness and a dense-only baseline.

## Day 5, Dec 20

- Added the reranker. It uses bge-reranker-v2-m3 in int8 through fastembed and turns logits into 0 to 1 scores with a sigmoid.
- Added `retrieve`: hybrid search for 50 per list, the top 20 fused, rerank, keep the best 6 with a score of at least 0.20, and refuse when none qualifies.
- Added the eval harness in `evals/`: a question loader with strict checks, a corpus loader, a check that every evidence phrase exists in the corpus, recall@5 by kind, refusal accuracy, and a Markdown report.
- Added a small corpus of 7 invented documents and 18 questions (8 single-hop, 5 multi-hop, 5 unanswerable) to test the harness.
- Added a dense-only config as the baseline, next to hybrid and hybrid plus rerank.
- Tests use fake models, so they run without a download. Three tests with the real reranker run in CI and check the 0.20 threshold on one relevant and one unrelated passage.
- CI now runs the harness with the real models and writes the table to the job summary.
- 197 tests pass locally, with 4 skipped that need the real models.
- Next: question decomposition, the cited draft and claim extraction.

## Day 6, Dec 21 (verified-rag)

- Added `LlmClient`. One OpenAI-format client with a fallback provider, a disk cache for temperature 0, and JSON replies validated with Pydantic and retried once. `httpx` is now a runtime dependency.
- Added question decomposition into SIMPLE or MULTI_HOP with up to 4 sub-queries, falling back to the original question when the model fails.
- Added evidence merging: each sub-query is searched and reranked, duplicates are removed, and up to 8 chunks are picked round-robin so every hop keeps some evidence.
- Added the cited draft prompt. It shows chunks in id tags, asks for a `[chunk_id]` after each factual sentence, and treats chunk text as data.
- Added claim extraction in code: sentence splitting, citation regex, and a reason for claims with no valid citation.
- A flow test runs plan, search, draft and claims on real Postgres with a scripted model.
- 278 tests pass locally. No real model was called, so nothing here is measured yet.
- Next: the verifier call, re-retrieval, the `/query` endpoint and traces.

## Day 7, Dec 23 (verified-rag)

- Added the claim verifier. One call per claim with only its cited chunks, three labels, JSON checked with Pydantic. A failed call counts as not supported. Uncited claims are checked against all evidence. At most 12 claims per draft.
- Added the answer pipeline: plan, evidence, draft, claims, verify. Failed claims trigger one retry that searches with each failed claim, adds up to 3 new chunks, writes a new draft and checks again. Claims that still fail are removed.
- Added the trace recorder and a `query_traces` table. Every step of a query is stored, and `GET /traces/{id}` is limited to the tenant that made it.
- Added `POST /query`. It returns the answer, the kept claims, citations, counts and a trace id. Removed sentences stay in the trace only.
- A draft that cannot be written is a 502 with a saved trace. A missing model setting is a 503.
- 324 tests pass locally. Mutation checks: removing the retry cap, the new chunk cap, the query cap, the tenant filter on traces, the error handling or the supported filter fails a test. Still no real model call, so nothing here is measured.
- Next: the dataset builder and the leakage check.

## Day 8, Dec 24 (verified-rag)

- Added OpenTelemetry spans: a root span `rag.query` and one child per step. Attributes hold counts only. The exporter turns on only when an endpoint is set. The stored trace gets the OTel trace id.
- Added the verifier dataset code in `finetune/`: example format shared with the runtime prompt, rule-based perturbations (number, date, entity, negation, added detail, unrelated sentence), synthetic example builder, MinHash near-duplicate removal, leakage check against the eval corpus and questions, ANLI and HaluEval converters, and the `build_dataset` command with a group-aware split.
- 435 tests pass locally with the database, 4 skipped. Mutation checks killed the leakage thresholds and kinds, the dedupe label scope and threshold, the split balance and cap, and the exit codes. Two mutants are equivalent (a different random seed per split, and the order a split is filled in).
- No real dataset was built yet and no model was trained. The public sets cannot be downloaded in this environment.
- Next: first synthetic pairs from real documents, dataset stats, and the training script.

## Day 9, Dec 25 (verified-rag)

- Added `finetune/prepare_docs.py`. It cleans markdown pages to plain text and writes a sources manifest (origin, commit, licence, page list). 98 Kubernetes concept pages were used, 162,802 words. The cleaned text stays out of git.
- Fixed three problems found by reading sample pairs: hard-wrapped lines split sentences, entity swaps used words at the start of a sentence, and claims could be fragments. Added a rule that a replacement name must appear after the same previous word in the pages.
- Built the dataset from the real pages. Train 3999, val 498, test 498, balanced by label, 0 leaks against the evaluation corpus.
- Added `finetune/stats.py` and committed `docs/dataset_stats.md` from its output. It shows 0 groups in two splits and 21 claims in two splits.
- 514 tests pass locally with the database, 4 skipped. Mutation checks on the context rule and the stats module were all killed by tests.
- Weak spots are in ADR 0014: some entity swaps are still odd, and added-detail claims use fixed phrases.
- Next: the training script, then QLoRA on PACE.

## Day 10, Dec 26 (verified-rag)

- Added the training config loader, the row encoder with prompt masking, the padding function and the `train_lora` command. Added the PACE job script and a `train` dependency group.
- A dry run on the real dataset prints 1333 rows per label in train, 166 per label in val, and a plan of 250 steps per epoch, 500 in total.
- 56 new tests. They use a fake tokenizer, so they check the masking, the length limit, the padding and the settings checks, not the model code.
- Mutation checks: removing the placeholder check, the unknown setting check, the zero checks, the dropout bound, the integer check, the prompt mask, the end token, the length limit, the padding mask, the step rounding, the dry-run exit and the epochs override each fail a test.
- Not run: the model loading and the trainer. There is no GPU and no model download here. The first run happens on PACE.
- Next: merge weights, GGUF export and held-out F1 once a run exists, and the model id decision.


## Day 11, Dec 28 (verified-rag)

- Added `merge_lora`, `predict` and `score_verifier`, and a GGUF script for PACE.
- The scorer prints accuracy, per-label precision, recall and F1, and macro F1. It reads whole label words, so UNSUPPORTED is not read as SUPPORTED.
- 23 new tests, 593 in total. One of 8 hand-made scorer bugs survived at first (F1 as a plain mean) and a new test now catches it.
- Not run: merge, predict and the GGUF conversion. There is no GPU here. The F1 number needs the PACE run.
- Next: the ablation table, the report and the model card once there is a run.
