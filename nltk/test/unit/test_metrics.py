import unittest

from nltk.collocations import TrigramCollocationFinder
from nltk.metrics import (
    BigramAssocMeasures,
    QuadgramAssocMeasures,
    TrigramAssocMeasures,
)

## Test the likelihood ratio metric

_DELTA = 1e-8
_NEGATIVE_COUNTS = "contingency table contains negative counts"


class TestLikelihoodRatio(unittest.TestCase):
    def test_lr_bigram(self):
        self.assertAlmostEqual(
            BigramAssocMeasures.likelihood_ratio(2, (4, 4), 20),
            2.4142743368419755,
            delta=_DELTA,
        )
        self.assertAlmostEqual(
            BigramAssocMeasures.likelihood_ratio(1, (1, 1), 1), 0.0, delta=_DELTA
        )
        self.assertRaisesRegex(
            ValueError,
            _NEGATIVE_COUNTS,
            BigramAssocMeasures.likelihood_ratio,
            *(0, (2, 2), 2),
        )

    def test_lr_trigram(self):
        self.assertAlmostEqual(
            TrigramAssocMeasures.likelihood_ratio(1, (1, 1, 1), (1, 1, 1), 2),
            5.545177444479562,
            delta=_DELTA,
        )
        self.assertAlmostEqual(
            TrigramAssocMeasures.likelihood_ratio(1, (1, 1, 1), (1, 1, 1), 1),
            0.0,
            delta=_DELTA,
        )
        self.assertRaisesRegex(
            ValueError,
            _NEGATIVE_COUNTS,
            TrigramAssocMeasures.likelihood_ratio,
            *(1, (1, 1, 2), (1, 1, 2), 2),
        )

    def test_lr_quadgram(self):
        self.assertAlmostEqual(
            QuadgramAssocMeasures.likelihood_ratio(
                1, (1, 1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1, 1), 2
            ),
            8.317766166719343,
            delta=_DELTA,
        )
        self.assertAlmostEqual(
            QuadgramAssocMeasures.likelihood_ratio(
                1, (1, 1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1, 1), 1
            ),
            0.0,
            delta=_DELTA,
        )
        self.assertRaisesRegex(
            ValueError,
            _NEGATIVE_COUNTS,
            QuadgramAssocMeasures.likelihood_ratio,
            *(1, (1, 1, 1, 1), (1, 1, 1, 1, 1, 2), (1, 1, 1, 1), 1),
        )


class TestNegativeContingency(unittest.TestCase):
    def test_other_measures(self):
        cases = [
            (
                BigramAssocMeasures,
                (0, (2, 2), 2),
                ["chi_sq", "fisher", "jaccard", "phi_sq"],
            ),
            (
                TrigramAssocMeasures,
                (1, (1, 1, 2), (1, 1, 2), 2),
                ["chi_sq", "jaccard"],
            ),
            (
                QuadgramAssocMeasures,
                (1, (1, 1, 1, 1), (1, 1, 1, 1, 1, 2), (1, 1, 1, 1), 1),
                ["chi_sq", "jaccard"],
            ),
        ]
        for measures, marginals, names in cases:
            for name in names:
                with self.subTest(measures=measures.__name__, measure=name):
                    with self.assertRaisesRegex(ValueError, _NEGATIVE_COUNTS):
                        getattr(measures, name)(*marginals)

    def test_trigram_finder_small_sample(self):
        finder = TrigramCollocationFinder.from_words(["borrower"] * 6 + ["page"])
        finder.apply_freq_filter(3)
        for measure in [
            TrigramAssocMeasures.likelihood_ratio,
            TrigramAssocMeasures.chi_sq,
        ]:
            with self.subTest(measure=measure.__name__):
                with self.assertRaisesRegex(ValueError, _NEGATIVE_COUNTS):
                    finder.nbest(measure, 8)
