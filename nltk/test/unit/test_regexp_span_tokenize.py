import pytest

from nltk.tokenize import RegexpTokenizer

TEXTS = ["a,,b", ",a", ",,", "a,", "", "abc", "a,b"]


@pytest.mark.parametrize("text", TEXTS)
def test_spans_match_tokens_when_empty_tokens_kept(text):
    tokenizer = RegexpTokenizer(",", gaps=True, discard_empty=False)
    spans = list(tokenizer.span_tokenize(text))
    assert [text[a:b] for a, b in spans] == tokenizer.tokenize(text)


@pytest.mark.parametrize("text", TEXTS)
def test_spans_match_tokens_when_empty_tokens_discarded(text):
    tokenizer = RegexpTokenizer(",", gaps=True)
    spans = list(tokenizer.span_tokenize(text))
    assert [text[a:b] for a, b in spans] == tokenizer.tokenize(text)


def test_span_offsets_with_adjacent_separators():
    tokenizer = RegexpTokenizer(",", gaps=True, discard_empty=False)
    assert list(tokenizer.span_tokenize("a,,b")) == [(0, 1), (2, 2), (3, 4)]
