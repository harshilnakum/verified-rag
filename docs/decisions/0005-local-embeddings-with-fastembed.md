# 0005: Local bge-small embeddings through fastembed

## Decision

Chunks are embedded on the local machine with BAAI/bge-small-en-v1.5 (384 dimensions) through fastembed, which runs the model with ONNX on the CPU. Documents never go to a hosted embedding service. Every vector is scaled to length 1 before it is stored, so cosine distance and dot product agree.

Each chunk is embedded as its heading path followed by its text. The stored content is the plain text. Queries get the bge instruction prefix, documents do not. The model is loaded on first use, so importing the package stays fast and tests can pass in a fake model.

## Why

Documents can be private. Keeping embedding local removes that risk and the cost. bge-small is small enough for an 8 GB laptop and good enough for retrieval at this size.

The heading path tells the model what section a chunk belongs to, so a short chunk like "Set it to 30" still carries its topic. Keeping the stored content plain means the BM25 index and the citations show only the real text.

## Options considered

- sentence-transformers. Same model, but it needs PyTorch, which is a big install and a slow CI job.
- A llama.cpp embedding server. One runtime for everything, but it needs a running server for every test.
- A hosted embedding API. Better models, but documents leave the machine and it costs money.

## Downside

fastembed offers fewer models than sentence-transformers. bge-small is weaker than larger models on hard queries, and the 384 dimension size is fixed in the schema, so a model change needs a migration and a full re-embed. Text over 512 tokens is cut by the model, which is why chunks are capped at 300 words. The real model could not be downloaded in the build workspace, so the model test runs in CI and on a laptop, and unit tests use a fake model.
