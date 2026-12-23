import hashlib
import json

from verified_rag.embed import DIMENSIONS, normalize
from verified_rag.llm import LlmError, LlmResult, parse_json
from verified_rag.retrieve import STATUS_OK, STATUS_REFUSED, Retrieval


class FakeModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        for text in texts:
            yield fake_vector(len(text))


def fake_vector(seed):
    values = []
    for i in range(DIMENSIONS):
        values.append(float(seed + i + 1))
    return values


class FakeCrossEncoder:
    def __init__(self, logits):
        self.logits = logits
        self.calls = []

    def rerank(self, query, documents, batch_size=64):
        self.calls.append((query, list(documents), batch_size))
        return iter(self.logits[: len(documents)])


class FixedReranker:
    def __init__(self, scores):
        self.scores = scores

    def score(self, query, texts):
        return self.scores[: len(texts)]


class OverlapReranker:
    def score(self, query, texts):
        words = set(query.lower().split())
        scores = []
        for text in texts:
            found = set(text.lower().split())
            shared = len(words & found)
            scores.append(shared / max(len(words), 1))
        return scores


class HashEmbedder:
    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            vectors.append(hashed_vector(text))
        return vectors

    def embed_query(self, text):
        return hashed_vector(text)


def hashed_vector(text):
    values = [0.0] * DIMENSIONS
    for word in text.lower().split():
        digest = hashlib.md5(word.strip(".,?$").encode("utf-8")).digest()
        slot = int.from_bytes(digest[:4], "big") % DIMENSIONS
        values[slot] += 1.0
    return normalize(values)


class ScriptedLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete_json(self, messages, model_class, retries=1, max_tokens=1024):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        try:
            return parse_json(reply, model_class)
        except ValueError as error:
            raise LlmError("no valid JSON after retry: " + str(error)) from error

    def complete(self, messages, temperature=0.0, max_tokens=1024):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(messages)
        return LlmResult(reply, "scripted")


def verdict_json(label="SUPPORTED", reason="the passage says so"):
    return json.dumps({"label": label, "reason": reason})


class FakeSearch:
    def __init__(self, table, default=None):
        self.table = table
        self.default = default
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        hits = self.table.get(query, self.default)
        if not hits:
            return Retrieval(STATUS_REFUSED, [], 0.0, 0)
        return Retrieval(STATUS_OK, list(hits), 0.9, len(hits))
