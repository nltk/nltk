from nltk.text import ContextIndex


def test_similar_words_uses_normalized_query_for_ranking_and_exclusion():
    tokens = "a cat sat a fox sat the cat ran the dog ran the dog ran".split()
    index = ContextIndex(tokens, key=str.lower)

    assert index.similar_words("Cat") == ["dog", "fox"]
