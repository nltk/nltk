import unittest

from nltk.classify.naivebayes import NaiveBayesClassifier


class NaiveBayesClassifierTest(unittest.TestCase):
    def test_simple(self):
        training_features = [
            ({"nice": True, "good": True}, "positive"),
            ({"bad": True, "mean": True}, "negative"),
        ]

        classifier = NaiveBayesClassifier.train(training_features)

        result = classifier.prob_classify({"nice": True})
        self.assertTrue(result.prob("positive") > result.prob("negative"))
        self.assertEqual(result.max(), "positive")

        result = classifier.prob_classify({"bad": True})
        self.assertTrue(result.prob("positive") < result.prob("negative"))
        self.assertEqual(result.max(), "negative")

    def test_feature_order(self):
        # Both labels have the same prior and the same eight matches and
        # eight mismatches. Rounding used to break the tie in opposite ways.
        classifier = NaiveBayesClassifier.train(
            [
                ({i: i < 8 for i in range(16)}, "a"),
                ({i: i >= 8 for i in range(16)}, "b"),
            ]
        )
        forward = dict.fromkeys(range(16), True)
        backward = dict.fromkeys(reversed(range(16)), True)

        for features in (forward, backward):
            result = classifier.prob_classify(features)
            self.assertEqual(result.prob("a"), result.prob("b"))
        self.assertEqual(classifier.classify(forward), classifier.classify(backward))

    def test_tied_labels_need_not_be_orderable(self):
        classifier = NaiveBayesClassifier.train(
            [
                ({i: i < 8 for i in range(16)}, "a"),
                ({i: i >= 8 for i in range(16)}, 1),
            ]
        )
        forward = dict.fromkeys(range(16), True)
        backward = dict.fromkeys(reversed(range(16)), True)
        labels = classifier.classify_many([forward, backward])

        self.assertEqual(labels, ["a", "a"])
        for result in classifier.prob_classify_many([forward, backward]):
            self.assertEqual(result.max(), "a")
            self.assertEqual(result.prob("a"), result.prob(1))
