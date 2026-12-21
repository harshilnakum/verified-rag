import math

MODEL_NAME = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_BATCH_SIZE = 16


class Reranker:
    def __init__(self, model=None, batch_size=DEFAULT_BATCH_SIZE):
        self.model = model
        self.batch_size = batch_size

    def score(self, query, texts):
        if len(texts) == 0:
            return []
        model = self.get_model()
        raw = model.rerank(query, texts, batch_size=self.batch_size)
        scores = []
        for value in raw:
            scores.append(sigmoid(float(value)))
        return scores

    def get_model(self):
        if self.model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self.model = TextCrossEncoder(MODEL_NAME)
        return self.model


def rerank_hits(reranker, query, hits):
    texts = []
    for hit in hits:
        texts.append(hit_text(hit))
    scores = reranker.score(query, texts)
    if len(scores) != len(hits):
        raise ValueError("reranker returned the wrong number of scores")
    for i in range(len(hits)):
        hits[i].rerank_score = scores[i]
    ordered = list(hits)
    ordered.sort(key=sort_key)
    return ordered


def hit_text(hit):
    if hit.section_path == "":
        return hit.content
    return hit.section_path + "\n\n" + hit.content


def sort_key(hit):
    return (-hit.rerank_score, hit.chunk_id)


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    shrunk = math.exp(value)
    return shrunk / (1.0 + shrunk)
