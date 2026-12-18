from verified_rag.embed import DIMENSIONS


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
