import numpy

from nltk.cluster import EMClusterer

VECTORS = [numpy.array(f) for f in [[0.5, 0.5], [1.5, 0.5], [1, 3]]]
MEANS = [[4, 2], [4, 2.01]]


def test_cluster_prints_nothing_without_trace(capsys):
    EMClusterer(MEANS).cluster(VECTORS)
    assert capsys.readouterr().out == ""


def test_numpy_priors_accepted():
    clusterer = EMClusterer(MEANS, priors=numpy.array([0.5, 0.5]))
    assert len(clusterer.cluster(VECTORS, True)) == 3


def test_numpy_covariance_matrices_accepted():
    covariances = numpy.array([numpy.identity(2), numpy.identity(2)])
    clusterer = EMClusterer(MEANS, covariance_matrices=covariances)
    assert len(clusterer.cluster(VECTORS, True)) == 3
