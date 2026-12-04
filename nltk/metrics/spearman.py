# Natural Language Toolkit: Spearman Rank Correlation
#
# Copyright (C) 2001-2026 NLTK Project
# Author: Joel Nothman <jnothman@student.usyd.edu.au>
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""
Tools for comparing ranked lists.
"""

from collections import Counter
from statistics import StatisticsError, correlation


def _average_ranks(ranks):
    """Assign consecutive positions, averaging the positions of tied ranks."""
    counts = Counter(ranks)
    positions = {}
    start = 0
    for rank in sorted(counts):
        count = counts[rank]
        positions[rank] = start + (count - 1) / 2
        start += count
    return [positions[rank] for rank in ranks]


def spearman_correlation(ranks1, ranks2):
    """Returns the Spearman correlation coefficient for two rankings, which
    should be dicts or sequences of (key, rank). The coefficient ranges from
    -1.0 (ranks are opposite) to 1.0 (ranks are identical). Rank positions
    are computed over the shared keys, with ties given their average position.

    Returns 0.0 if fewer than two keys are shared or only one ranking is
    constant. Returns 1.0 if at least two keys are shared and both rankings
    are constant.
    """
    ranks1 = dict(ranks1)
    ranks2 = dict(ranks2)
    shared = [(rank, ranks2[key]) for key, rank in ranks1.items() if key in ranks2]
    if len(shared) < 2:
        return 0.0

    first, second = zip(*shared)
    first_ranks = _average_ranks(first)
    second_ranks = _average_ranks(second)
    try:
        return correlation(first_ranks, second_ranks)
    except StatisticsError:
        return float(len(set(first)) == len(set(second)) == 1)


def ranks_from_sequence(seq):
    """Given a sequence, yields each element with an increasing rank, suitable
    for use as an argument to ``spearman_correlation``.
    """
    return ((k, i) for i, k in enumerate(seq))


def ranks_from_scores(scores, rank_gap=1e-15):
    """Given a sequence of (key, score) tuples, yields each key with an
    increasing rank, tying with previous key's rank if the difference between
    their scores is less than rank_gap. Suitable for use as an argument to
    ``spearman_correlation``.
    """
    prev_score = None
    rank = 0
    for i, (key, score) in enumerate(scores):
        try:
            if abs(score - prev_score) > rank_gap:
                rank = i
        except TypeError:
            pass

        yield key, rank
        prev_score = score
