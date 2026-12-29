from itertools import permutations

from nltk.probability import CrossValidationProbDist, DictionaryProbDist, FreqDist


def test_cross_validation_prob_dist():
    freqdists = [FreqDist("aab"), FreqDist("aab"), FreqDist("abc")]
    probdist = CrossValidationProbDist(freqdists, bins=3)

    assert probdist.samples() == {"a", "b", "c"}
    assert probdist.prob("a") > probdist.prob("b") > probdist.prob("c")
    assert probdist.max() == "a"


def test_dictionary_prob_dist_ties():
    # Keep the existing tie-break for comparable samples.
    assert DictionaryProbDist({"a": 0.5, "b": 0.5}).max() == "b"
    assert DictionaryProbDist({"a": 0.5, 1: 0.5}).max() == "a"
    assert DictionaryProbDist({1: 0.5, "a": 0.5}).max() == 1
    assert DictionaryProbDist({"a": 0.25, 1: 0.25, "b": 0.5}).max() == "b"


def test_only_maximal_samples_break_ties():
    # A lower probability tie between mixed labels must not affect the winner.
    entries = [("x", 0.125), (1, 0.125), ("a", 0.375), ("b", 0.375)]
    for order in permutations(entries):
        assert DictionaryProbDist(dict(order)).max() == "b"
