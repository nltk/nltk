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

    def test_hungarian_long_o_and_u_letters(self):
        """
        Hungarian ő (U+0151) and ű (U+0171) count as vowels, and the case
        endings -ről, -ből and -től are removed after them like after other
        vowels.
        """
        stemmer = SnowballStemmer("hungarian")
        expected = {
            "házról": "ház",
            "kőről": "kő",
            "adófizetőktől": "adófizető",
            "tűből": "tű",
        }
        for word, stem in expected.items():
            with self.subTest(word=word):
                self.assertEqual(stem, stemmer.stem(word))
