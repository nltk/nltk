import pytest

from nltk.probability import CrossValidationProbDist, FreqDist, KneserNeyProbDist


def test_cross_validation_prob_dist():
    freqdists = [FreqDist("aab"), FreqDist("aab"), FreqDist("abc")]
    probdist = CrossValidationProbDist(freqdists, bins=3)

    assert probdist.samples() == {"a", "b", "c"}
    assert probdist.prob("a") > probdist.prob("b") > probdist.prob("c")
    assert probdist.max() == "a"


def test_kneser_ney_backoff_normalizes_seen_context():
    fd = FreqDist(
        {
            ("a", "b", "c"): 2,
            ("a", "b", "d"): 1,
            ("x", "b", "c"): 1,
            ("y", "b", "c"): 1,
            ("x", "b", "e"): 1,
        }
    )
    kn = KneserNeyProbDist(fd)

    # "e" is unseen after ("a", "b"), so it gets the leftover mass of the context
    assert kn.prob(("a", "b", "e")) == pytest.approx(0.5)
    # and the probabilities of a seen context add up to one
    assert sum(kn.prob(("a", "b", w)) for w in "abcdexy") == pytest.approx(1.0)
