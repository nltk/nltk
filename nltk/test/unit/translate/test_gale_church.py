from nltk.translate.gale_church import (
    BIG_DISTANCE,
    LanguageIndependent,
    align_blocks,
    align_log_prob,
)


def test_long_unmatched_source_sentence_keeps_links():
    assert align_blocks([60, 40, 400], [60, 40]) == [(0, 0), (1, 1), (2, 1)]


def test_long_unmatched_target_sentence_keeps_links():
    assert align_blocks([60, 40], [60, 40, 400]) == [(0, 0), (1, 1), (1, 2)]


def test_long_sentences_still_align():
    assert align_blocks([500, 299], [500]) == [(0, 0), (1, 0)]


def test_probability_underflow_uses_big_distance():
    assert (
        align_log_prob(0, 0, [1_000_000], [1], (1, 1), LanguageIndependent)
        == BIG_DISTANCE
    )
