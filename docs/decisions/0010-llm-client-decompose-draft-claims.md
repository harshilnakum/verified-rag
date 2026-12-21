# 0010: One LLM client, question decomposition, cited drafts and claims

## Decision

**One client for every model call.** `LlmClient` speaks the OpenAI chat format, so Gemini, Groq and OpenRouter all work by changing the base URL, key and model name in `.env`. A timeout, a transport error, a 429 or a 5xx on the primary provider is retried once on the fallback provider. Other errors, such as a 400, are raised at once, because a second provider would not fix a bad request. Replies at temperature 0 are cached on disk under `.llm_cache/`, keyed by a hash of the model and the messages. The API key is never part of the key or the file. Failed calls and invalid JSON are never cached.

**JSON by prompt, checked in code.** Structured answers are requested in the prompt, parsed, and validated with Pydantic. One bad reply triggers one retry that shows the model its own reply and the error. A reply that was valid after a retry is cached under the original question, so the next run does not pay for the retry.

**Decomposition.** The model labels a question SIMPLE or MULTI_HOP and writes up to 4 short sub-queries. A SIMPLE question keeps its own text, so the model's rewording is never trusted. A MULTI_HOP plan with fewer than two distinct queries becomes SIMPLE. If the call fails, the question is searched as it is and `failed` is set so a trace can show it.

**Evidence merge.** Each sub-query is retrieved and reranked on its own, with the Day 5 threshold of 0.20. The chunks are merged with duplicates removed, taking the best unused chunk from each sub-query in turn, up to 8 in total. A sub-query that finds nothing is listed as unanswered and is mentioned in the draft prompt. If every sub-query finds nothing, the result is a refusal and no draft is written.

**Cited draft.** The prompt shows each chunk in a tag with its id and asks for `[chunk_id]` after every factual sentence. Text inside chunk tags is declared to be data. A closing chunk tag inside a document is rewritten so a document cannot end its own block early.

**Claims.** Claims are found in code. The draft is split into sentences (handling decimals, abbreviations, initials, bullets and tags placed after the period), the tags are read with a regex, and each sentence becomes a claim with its valid chunk ids. A claim with no tag is NO_CITATION and a claim whose tags are all unknown is INVALID_CITATION. Neither is sent to the verifier.

## Why

A single client with a cache keeps runs repeatable, saves free-tier quota during development, and gives one place to add traces. Prompt JSON works on every provider and model. Splitting sentences in code costs no call, never invents or drops a claim, and is exact to test.

## Options considered

- Provider JSON-schema mode or function calling: fewer retries, but support differs across the free providers in the fallback chain.
- An LLM that rewrites the draft into atomic claims: finer checks but one more call, and the output has to be matched back to the citations.
- Pooling all chunks by score, or keeping all 24: either lets one hop crowd out another, or makes the draft prompt long.
- Failing the request when decomposition fails: one flaky free-tier call would stop every query.

## Downsides

- A sentence with two facts is one claim, so the verifier may mark a mostly correct sentence unsupported.
- Every sentence is a claim, including honest ones like "the documents do not say". Without a tag they are marked NO_CITATION.
- The sentence splitter is rule based. A new abbreviation can split a sentence in the wrong place.
- Nothing here has been run against a real model. All tests use scripted replies, so the prompts are unmeasured.
- The cache keeps old answers until the folder is deleted, so changing a prompt only changes the key because the messages change.
