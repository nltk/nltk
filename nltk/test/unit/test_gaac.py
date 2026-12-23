import pytest

from nltk.cluster import GAAClusterer

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("normalise", [False, True])
def test_gaac_centroids_live_in_the_svd_space(normalise):
    # Two well separated groups in 3 dimensions, reduced to 2 with SVD.
    # The centroids used to be built from the unreduced vectors, so they
    # stayed 3-dimensional and classify() failed with a shape mismatch.
    vectors = [
        np.array(vector)
        for vector in [
            [3.0, 1.0, 0.5],
            [4.0, 1.0, 0.5],
            [-3.0, -1.0, 0.5],
            [-4.0, -1.0, 0.5],
        ]
    ]
    originals = [vector.copy() for vector in vectors]
    clusterer = GAAClusterer(2, normalise=normalise, svd_dimensions=2)
    clusterer.cluster(vectors)

    assert [centroid.shape for centroid in clusterer._centroids] == [(2,), (2,)]
    for centroid, group in zip(clusterer._centroids, clusterer.dendrogram().groups(2)):
        expected = np.mean([clusterer.vector(vector) for vector in group], axis=0)
        np.testing.assert_allclose(centroid, expected)

    labels = [clusterer.classify(vector) for vector in vectors]
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    for vector, original in zip(vectors, originals):
        np.testing.assert_array_equal(vector, original)


@pytest.mark.parametrize("normalise", [False, True])
def test_gaac_centroids_without_svd(normalise):
    vectors = [
        np.array(vector)
        for vector in [[3.0, 1.0], [4.0, 1.0], [-3.0, -1.0], [-4.0, -1.0]]
    ]
    originals = [vector.copy() for vector in vectors]
    clusterer = GAAClusterer(2, normalise=normalise)
    clusterer.cluster(vectors)

    for centroid, group in zip(clusterer._centroids, clusterer.dendrogram().groups(2)):
        if normalise:
            group = [vector / np.linalg.norm(vector) for vector in group]
        np.testing.assert_allclose(centroid, np.mean(group, axis=0))
    for vector, original in zip(vectors, originals):
        np.testing.assert_array_equal(vector, original)
