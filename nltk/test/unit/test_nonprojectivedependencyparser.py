import pytest

from nltk.grammar import DependencyGrammar
from nltk.parse import NonprojectiveDependencyParser

_GRAMMAR = DependencyGrammar.fromstring(
    """
    'taught' -> 'man' | 'dog' | 'to'
    'man' -> 'the'
    'dog' -> 'his'
    'to' -> 'play'
    """
)


def test_parse_grammatical_sentence():
    parser = NonprojectiveDependencyParser(_GRAMMAR)
    (graph,) = parser.parse(["the", "man", "taught", "his", "dog", "to", "play"])
    assert graph.root["word"] == "taught"


@pytest.mark.parametrize(
    "tokens",
    [
        ["the", "taught"],
        ["his", "man", "the", "dog"],
        ["the", "cat", "taught"],
        [],
    ],
)
def test_parse_without_single_root_yields_no_parses(tokens):
    parser = NonprojectiveDependencyParser(_GRAMMAR)
    assert list(parser.parse(tokens)) == []


def test_parse_cyclic_grammar_yields_no_parses():
    grammar = DependencyGrammar.fromstring(
        """
        'a' -> 'b'
        'b' -> 'a'
        """
    )
    parser = NonprojectiveDependencyParser(grammar)
    assert list(parser.parse(["a", "b"])) == []
