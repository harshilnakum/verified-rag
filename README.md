# verified-rag

[![CI](https://github.com/harshilnakum/verified-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/harshilnakum/verified-rag/actions/workflows/ci.yml)

Question answering over PDF, Markdown and HTML documents with a claim-level check on every answer.

Retrieval combines dense search and BM25, merged with reciprocal rank fusion and reranked. A drafted answer is split into claims, a verifier labels each claim as supported, unsupported or contradicted, weak claims trigger another retrieval pass, and the service refuses when the evidence is missing.

## Status

In development. The verifier is a small open model fine-tuned with QLoRA and compared against an API verifier on a held-out question set.

## License

MIT
