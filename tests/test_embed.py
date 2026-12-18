import math
import os

import pytest

from verified_rag.embed import (
    DIMENSIONS,
    QUERY_PREFIX,
    Embedder,
    normalize,
    vector_literal,
)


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


def length_of(values):
    total = 0.0
    for number in values:
        total += number * number
    return math.sqrt(total)


def test_vectors_have_unit_length():
    embedder = Embedder(FakeModel())
    vectors = embedder.embed_documents(["a", "bb", "ccc"])
    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == DIMENSIONS
        assert length_of(vector) == pytest.approx(1.0)


def test_order_of_vectors_matches_order_of_texts():
    embedder = Embedder(FakeModel())
    vectors = embedder.embed_documents(["a", "bbbb"])
    assert vectors[0] == normalize(fake_vector(1))
    assert vectors[1] == normalize(fake_vector(4))


def test_batches_follow_batch_size():
    model = FakeModel()
    embedder = Embedder(model, batch_size=2)
    embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert model.calls == [["a", "b"], ["c", "d"], ["e"]]


def test_empty_input_gives_no_vectors():
    model = FakeModel()
    assert Embedder(model).embed_documents([]) == []
    assert model.calls == []


def test_query_gets_instruction_prefix():
    model = FakeModel()
    Embedder(model).embed_query("what is raft")
    assert model.calls == [[QUERY_PREFIX + "what is raft"]]


def test_query_returns_one_normalized_vector():
    vector = Embedder(FakeModel()).embed_query("hello")
    assert len(vector) == DIMENSIONS
    assert length_of(vector) == pytest.approx(1.0)


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError):
        normalize([1.0, 2.0, 3.0])


def test_zero_vector_stays_zero():
    result = normalize([0.0] * DIMENSIONS)
    assert result == [0.0] * DIMENSIONS


def test_normalize_accepts_numpy_like_values():
    import numpy

    raw = numpy.ones(DIMENSIONS, dtype=numpy.float32)
    result = normalize(raw)
    assert length_of(result) == pytest.approx(1.0)


def test_vector_literal_format():
    assert vector_literal([0.5, 1.0, -2.25]) == "[0.5,1,-2.25]"


def test_vector_literal_keeps_small_values():
    text = vector_literal([1.2345678e-05])
    assert text == "[1.2345678e-05]"


def dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") is None,
    reason="RUN_MODEL_TESTS is not set",
)
def test_real_model_ranks_similar_text_higher():
    embedder = Embedder()
    vectors = embedder.embed_documents(
        [
            "A cat sits on the mat.",
            "A kitten rests on a rug.",
            "Quarterly revenue grew twelve percent.",
        ]
    )
    assert len(vectors[0]) == DIMENSIONS
    assert dot(vectors[0], vectors[1]) > dot(vectors[0], vectors[2])
