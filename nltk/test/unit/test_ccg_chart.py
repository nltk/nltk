import pytest

from nltk.ccg import lexicon
from nltk.ccg.chart import CCGChart, CCGEdge, CCGLeafEdge
from nltk.ccg.combinator import BackwardApplication, ForwardApplication

LEX = lexicon.fromstring(
    r"""
    :- S, NP
    I => NP
    sleep => S\NP
    """
)


@pytest.fixture
def chart():
    chart = CCGChart(["I", "sleep"])
    for i, word in enumerate(chart.leaves()):
        chart.insert(CCGLeafEdge(i, LEX.categories(word)[0], word), ())
    # The same span and category, derived by two different combinators
    for combinator in (ForwardApplication, BackwardApplication):
        chart.insert(CCGEdge((0, 2), LEX.start(), combinator), ())
    return chart


def test_edge_length():
    assert CCGEdge((1, 4), LEX.start(), ForwardApplication).length() == 3


def test_select_edges_by_length(chart):
    assert [e.span() for e in chart.select(length=1)] == [(0, 1), (1, 2)]
    assert [e.span() for e in chart.select(length=2)] == [(0, 2), (0, 2)]


def test_edges_that_differ_only_in_combinator_can_be_sorted(chart):
    edges = list(chart.select(length=2))
    assert sorted(edges) == sorted(reversed(edges))


def test_pretty_format(chart):
    header, *rows = chart.pretty_format().splitlines()
    assert "I" in header and "sleep" in header
    assert len(rows) == 4
