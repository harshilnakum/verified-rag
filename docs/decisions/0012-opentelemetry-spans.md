# 0012: OpenTelemetry spans around each pipeline step

## Decision

Each `/query` run opens a root span `rag.query` and one child span per step: `rag.decompose`, `rag.retrieve`, `rag.draft`, `rag.verify` and `rag.re_retrieve`. A retry gives a second `rag.draft` and `rag.verify` and one `rag.re_retrieve`. The spans wrap the real work, so their length is the real time of the step.

Span attributes are counts, labels and flags only: the plan kind, the number of sub-queries, chunks, claims and failed claims, the retry round, the final status, and the number of model requests. They never hold the question, a draft, a claim or any chunk text, because those come from a customer's documents and traces may go to an outside collector. The full text stays in the `query_traces` table, which is tenant-scoped.

The library code only uses the OpenTelemetry API, so without a configured provider every span is a no-op. `main.py` calls `setup_telemetry()`, which installs a provider only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set (OTLP over HTTP, batched) or `VERIFIED_RAG_TRACE_CONSOLE=1` (print spans). The service name is `verified-rag`.

When a real trace id exists, the stored trace gets a step `otel` with the 32-character id, so one saved trace can be matched with the spans in a collector.

## Why

The saved trace answers "what did this answer do". Spans answer "where did the time go" and work with any collector, so the project does not depend on one tool. Keeping text out of the attributes means turning tracing on cannot leak documents.

## Options considered

- Langfuse only: good for model calls, but ties the project to one service.
- Build spans from the saved steps after the run: simpler, but the step times would only be offsets, not real durations.
- Put the text in span events for easier debugging: useful, but sends customer text to the collector.

## Weak spots

- Spans stop at the step. The individual model calls and the database queries inside a step are not separate spans, so a slow verify round shows as one block.
- Tests use an in-memory exporter. The OTLP exporter was only constructed, not run against a collector.
- The span carries no tenant id, so a collector cannot filter by tenant.
- There is no sampling setting. Every query is traced when a provider is on.
