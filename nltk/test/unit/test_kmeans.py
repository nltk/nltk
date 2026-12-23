import random
from unittest.mock import Mock

import pytest

from nltk.cluster import KMeansClusterer, euclidean_distance

numpy = pytest.importorskip("numpy")


@pytest.mark.parametrize("repeats", [1, 2, 3, 10])
def test_each_repeat_starts_from_new_random_means(repeats):
    vectors = [numpy.array(v) for v in [[3, 3], [1, 2], [4, 2], [4, 0], [2, 3], [3, 1]]]
    rng = random.Random(0)
    rng.sample = Mock(wraps=rng.sample)

    clusterer = KMeansClusterer(2, euclidean_distance, repeats=repeats, rng=rng)
    clusterer.cluster(vectors)

    assert rng.sample.call_count == repeats
