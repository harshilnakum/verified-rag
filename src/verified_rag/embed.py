import math


class Embedder:
    def __init__(self, model=None, batch_size=32):
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            model = self.get_model()
            for raw in model.embed(batch):
                vectors.append(normalize(raw))
        return vectors

    def embed_query(self, text):
        vectors = self.embed_documents([QUERY_PREFIX + text])
        return vectors[0]

    def get_model(self):
        if self.model is None:
            from fastembed import TextEmbedding

            self.model = TextEmbedding(MODEL_NAME)
        return self.model


def normalize(raw):
    values = []
    total = 0.0
    for item in raw:
        number = float(item)
        values.append(number)
        total += number * number
    if len(values) != DIMENSIONS:
        raise ValueError("expected " + str(DIMENSIONS) + " dimensions")
    length = math.sqrt(total)
    if length == 0.0:
        return values
    result = []
    for number in values:
        result.append(number / length)
    return result


def vector_literal(values):
    parts = []
    for number in values:
        parts.append(format(number, ".8g"))
    return "[" + ",".join(parts) + "]"


MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
