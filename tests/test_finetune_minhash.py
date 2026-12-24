from finetune.minhash import (
    LshIndex,
    MinHasher,
    estimate,
    jaccard,
    shingles,
    words_of,
)


def test_words_are_lowercase_and_drop_punctuation():
    assert words_of("Refunds: 30 DAYS, ok!") == ["refunds", "30", "days", "ok"]


def test_shingles_are_overlapping_word_windows():
    assert shingles("a b c d", 2) == {"a b", "b c", "c d"}


def test_short_text_is_one_shingle_and_empty_text_is_none():
    assert shingles("a b", 5) == {"a b"}
    assert shingles("  ...  ", 3) == set()


def test_jaccard_basics():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0


def test_identical_sets_have_identical_signatures():
    hasher = MinHasher()
    first = hasher.signature({"a b c", "b c d"})
    second = hasher.signature({"b c d", "a b c"})
    assert first == second
    assert estimate(first, second) == 1.0


def test_signature_length_follows_perms_and_is_seeded():
    assert len(MinHasher(perms=16).signature({"x"})) == 16
    one = MinHasher(seed=1).signature({"x y z"})
    two = MinHasher(seed=1).signature({"x y z"})
    other = MinHasher(seed=2).signature({"x y z"})
    assert one == two
    assert one != other


def test_estimate_tracks_the_true_overlap():
    hasher = MinHasher(perms=128)
    left = set()
    right = set()
    for number in range(100):
        left.add("w" + str(number))
    for number in range(50, 150):
        right.add("w" + str(number))
    true = jaccard(left, right)
    guess = estimate(hasher.signature(left), hasher.signature(right))
    assert abs(guess - true) < 0.15


def test_disjoint_sets_estimate_near_zero():
    hasher = MinHasher(perms=128)
    left = {"a" + str(n) for n in range(50)}
    right = {"b" + str(n) for n in range(50)}
    assert estimate(hasher.signature(left), hasher.signature(right)) < 0.1


def test_empty_set_signature_matches_nothing_real():
    hasher = MinHasher()
    empty = hasher.signature(set())
    real = hasher.signature({"a b c"})
    assert estimate(empty, real) == 0.0


def test_lsh_finds_similar_and_skips_different():
    hasher = MinHasher()
    base = {"w" + str(n) for n in range(40)}
    near = set(base)
    near.discard("w0")
    near.add("extra")
    far = {"z" + str(n) for n in range(40)}
    index = LshIndex()
    index.add("near", hasher.signature(near))
    index.add("far", hasher.signature(far))
    found = index.candidates(hasher.signature(base))
    assert "near" in found
    assert "far" not in found
