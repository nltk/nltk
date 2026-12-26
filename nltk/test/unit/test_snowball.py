import unittest

from nltk.stem.snowball import SnowballStemmer


class TestSnowballStemmer(unittest.TestCase):
    """Unit tests for the Snowball stemmer family."""

    def test_empty_string_handling(self):
        """
        Verify that stemming an empty string returns an empty string without
        crashing (CVE-2026-14597). Tests all supported Snowball languages.
        """
        for language in SnowballStemmer.languages:
            with self.subTest(language=language):
                stemmer = SnowballStemmer(language)
                self.assertEqual(
                    stemmer.stem(""),
                    "",
                    f"Stemmer for '{language}' failed to return empty string.",
                )

    def test_arabic_stem_does_not_depend_on_previous_calls(self):
        """
        A reused Arabic stemmer gives the same stems as a fresh one for each
        word, whatever it has stemmed before.
        """
        words = ["كتبهم", "أارتحلتم", "كتبهم", "أارتحلتم", "المدرسون", "يكتبون"]
        reused = SnowballStemmer("arabic")
        for word in words:
            with self.subTest(word=word):
                self.assertEqual(
                    SnowballStemmer("arabic").stem(word), reused.stem(word)
                )

    def test_arabic_stem_after_verb_suffix_removal(self):
        """
        Removing a verb suffix from one word does not change how the next word
        is stemmed.
        """
        stemmer = SnowballStemmer("arabic")
        stemmer.stem("كتبهم")
        self.assertEqual("ارتحل", stemmer.stem("أارتحلتم"))
