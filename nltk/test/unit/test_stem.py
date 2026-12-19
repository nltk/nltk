import unittest
from contextlib import closing

from nltk import data
from nltk.stem.lancaster import LancasterStemmer
from nltk.stem.porter import PorterStemmer
from nltk.stem.snowball import SnowballStemmer


class SnowballTest(unittest.TestCase):
    def test_arabic(self):
        """
        this unit testing for test the snowball arabic light stemmer
        this stemmer deals with prefixes and suffixes
        """
        # Test where the ignore_stopwords=True.
        ar_stemmer = SnowballStemmer("arabic", True)
        assert ar_stemmer.stem("الْعَرَبِــــــيَّة") == "عرب"
        assert ar_stemmer.stem("العربية") == "عرب"
        assert ar_stemmer.stem("فقالوا") == "قال"
        assert ar_stemmer.stem("الطالبات") == "طالب"
        assert ar_stemmer.stem("فالطالبات") == "طالب"
        assert ar_stemmer.stem("والطالبات") == "طالب"
        assert ar_stemmer.stem("الطالبون") == "طالب"
        assert ar_stemmer.stem("اللذان") == "اللذان"
        assert ar_stemmer.stem("من") == "من"
        # Test where the ignore_stopwords=False.
        ar_stemmer = SnowballStemmer("arabic", False)
        assert ar_stemmer.stem("اللذان") == "اللذ"  # this is a stop word
        assert ar_stemmer.stem("الطالبات") == "طالب"
        assert ar_stemmer.stem("الكلمات") == "كلم"
        # test where create the arabic stemmer without given init value to ignore_stopwords
        ar_stemmer = SnowballStemmer("arabic")
        assert ar_stemmer.stem("الْعَرَبِــــــيَّة") == "عرب"
        assert ar_stemmer.stem("العربية") == "عرب"
        assert ar_stemmer.stem("فقالوا") == "قال"
        assert ar_stemmer.stem("الطالبات") == "طالب"
        assert ar_stemmer.stem("الكلمات") == "كلم"

    def test_azerbaijani(self):
        stemmer = SnowballStemmer("azerbaijani")

        # One ending of each kind, from the outside in.
        assert stemmer.stem("mühasibdir") == "mühasib"
        assert stemmer.stem("Bakıdakı") == "bakı"
        assert stemmer.stem("şöbəsindən") == "şöbə"
        assert stemmer.stem("mühasibləri") == "mühasib"
        assert stemmer.stem("ustayla") == "usta"
        assert stemmer.stem("Rusiyanın") == "rusiya"
        assert stemmer.stem("arasında") == "arası"

        # A final vowel goes from every form, but only if it agrees with the
        # vowel before it; and a short word keeps it.
        assert stemmer.stem("sürücü") == "sürüc"
        assert stemmer.stem("sürücüyə") == "sürüc"
        assert stemmer.stem("media") == "media"
        assert stemmer.stem("Bakı") == "bakı"
        assert stemmer.stem("atası") == "atası"

        # k and q written back, not after e, and not inside a protected word.
        assert stemmer.stem("dəstəyi") == "dəstək"
        assert stemmer.stem("avadanlığı") == "avadanlıq"
        assert stemmer.stem("lisey") == "lisey"
        assert stemmer.stem("Qarabağı") == "qarabağ"
        assert stemmer.stem("Türkiyədə") == "türkiyə"

        # Capitals are lower-cased the Azerbaijani way, and a word lower-cased
        # the generic way (İ as i and a combining dot, I as i) gets the same
        # stem if only its first letter was a capital.
        assert stemmer.stem("İranda") == "iran"
        assert stemmer.stem("i\u0307randa") == "iran"
        assert stemmer.stem("İşığı") == "işıq"
        assert stemmer.stem("ışığı") == "işıq"
        assert stemmer.stem("BAKININ") == "bakı"

        # A long run of combining dots is dropped in linear time.
        assert stemmer.stem("i" + "\u0307" * 100_000 + "randa") == "iran"

        # Words of one syllable and the empty string are left alone.
        assert stemmer.stem("dar") == "dar"
        assert stemmer.stem("") == ""

        stemmer2 = SnowballStemmer("azerbaijani", ignore_stopwords=True)
        assert stemmer.stem("ildə") == "il"
        assert stemmer2.stem("ildə") == "ildə"

    def test_russian(self):
        stemmer_russian = SnowballStemmer("russian")
        assert stemmer_russian.stem("авантненькая") == "авантненьк"

    def test_german(self):
        stemmer_german = SnowballStemmer("german")
        stemmer_german2 = SnowballStemmer("german", ignore_stopwords=True)

        assert stemmer_german.stem("Schr\xe4nke") == "schrank"
        assert stemmer_german2.stem("Schr\xe4nke") == "schrank"

        assert stemmer_german.stem("keinen") == "kein"
        assert stemmer_german2.stem("keinen") == "keinen"

    def test_spanish(self):
        stemmer = SnowballStemmer("spanish")

        assert stemmer.stem("Visionado") == "vision"

        # The word 'algue' was raising an IndexError
        assert stemmer.stem("algue") == "algu"

        # Unaccented '-ucion' (a common misspelling of '-ución') was left
        # unstemmed, unlike the accented 'ución', the plural 'uciones' and the
        # parallel '-acion', all of which the algorithm already handles.
        assert stemmer.stem("constitucion") == "constitu"
        assert stemmer.stem("resolucion") == "resolu"

    def test_short_strings_bug(self):
        stemmer = SnowballStemmer("english")
        assert stemmer.stem("y's") == "y"


class PorterTest(unittest.TestCase):
    def _vocabulary(self):
        with closing(
            data.find("stemmers/porter_test/porter_vocabulary.txt").open(
                encoding="utf-8"
            )
        ) as fp:
            return fp.read().splitlines()

    def _test_against_expected_output(self, stemmer_mode, expected_stems):
        stemmer = PorterStemmer(mode=stemmer_mode)
        for word, true_stem in zip(self._vocabulary(), expected_stems):
            our_stem = stemmer.stem(word)
            assert our_stem == true_stem, (
                f"{word} should stem to {true_stem} in {stemmer_mode} mode "
                f"but got {our_stem}"
            )

    def test_vocabulary_martin_mode(self):
        """Tests all words from the test vocabulary provided by M Porter

        The sample vocabulary and output were sourced from
        https://tartarus.org/martin/PorterStemmer/voc.txt and
        https://tartarus.org/martin/PorterStemmer/output.txt
        and are linked to from the Porter Stemmer algorithm's homepage
        at https://tartarus.org/martin/PorterStemmer/
        """
        with closing(
            data.find("stemmers/porter_test/porter_martin_output.txt").open(
                encoding="utf-8"
            )
        ) as fp:
            self._test_against_expected_output(
                PorterStemmer.MARTIN_EXTENSIONS, fp.read().splitlines()
            )

    def test_vocabulary_nltk_mode(self):
        with closing(
            data.find("stemmers/porter_test/porter_nltk_output.txt").open(
                encoding="utf-8"
            )
        ) as fp:
            self._test_against_expected_output(
                PorterStemmer.NLTK_EXTENSIONS, fp.read().splitlines()
            )

    def test_vocabulary_original_mode(self):
        # The list of stems for this test was generated by taking the
        # Martin-blessed stemmer from
        # https://tartarus.org/martin/PorterStemmer/c.txt
        # and removing all the --DEPARTURE-- sections from it and
        # running it against Martin's test vocabulary.

        with closing(
            data.find("stemmers/porter_test/porter_original_output.txt").open(
                encoding="utf-8"
            )
        ) as fp:
            self._test_against_expected_output(
                PorterStemmer.ORIGINAL_ALGORITHM, fp.read().splitlines()
            )

        self._test_against_expected_output(
            PorterStemmer.ORIGINAL_ALGORITHM,
            data.find("stemmers/porter_test/porter_original_output.txt")
            .open(encoding="utf-8")
            .read()
            .splitlines(),
        )

    def test_oed_bug(self):
        """Test for bug https://github.com/nltk/nltk/issues/1581

        Ensures that 'oed' can be stemmed without throwing an error.
        """
        assert PorterStemmer().stem("oed") == "o"

    def test_lowercase_option(self):
        """Test for improvement on https://github.com/nltk/nltk/issues/2507

        Ensures that stems are lowercased when `to_lowercase=True`
        """
        porter = PorterStemmer()
        assert porter.stem("On") == "on"
        assert porter.stem("I") == "i"
        assert porter.stem("I", to_lowercase=False) == "I"
        assert porter.stem("Github") == "github"
        assert porter.stem("Github", to_lowercase=False) == "Github"

    def test_lowercase_irregular_forms_pool(self):
        """Test for bug: https://github.com/nltk/nltk/issues/3567

        Ensures that all stems are lowercased when `to_lowercase=True` and NLTK_EXTENSIONS is enabled
        """
        porter = PorterStemmer()

        assert porter.stem("News") == "news"
        assert porter.stem("News", to_lowercase=False) == "New"
        assert porter.stem("Howe") == "howe"
        assert porter.stem("Howe", to_lowercase=False) == "How"
        assert porter.stem("Sky") == "sky"
        assert porter.stem("Sky", to_lowercase=False) == "Ski"

    def test_long_run_of_y_no_recursionerror(self):
        """Regression test for the unbounded-recursion DoS (CWE-674).

        ``_is_consonant`` used to recurse once per preceding ``'y'``, so a token
        made of a long run of ``'y'`` overflowed the interpreter's recursion
        limit and raised an uncaught ``RecursionError``. The iterative
        implementation must handle a run far longer than that limit.
        """
        token = "y" * 100000
        result = PorterStemmer().stem(token)
        assert isinstance(result, str)


class LancasterTest(unittest.TestCase):
    def test_default_rules(self):
        stemmer = LancasterStemmer()
        expected = {
            "maximum": "maxim",
            "presumably": "presum",
            "multiply": "multiply",
            "provision": "provid",
            "owed": "ow",
            "ear": "ear",
            "saying": "say",
            "crying": "cry",
            "cement": "cem",
            "nationalization": "nat",
            "happiness": "happy",
            "running": "run",
            "Stemming": "stem",
            "don't": "don't",
        }
        assert {word: stemmer.stem(word) for word in expected} == expected

    def test_custom_rules(self):
        stemmer = LancasterStemmer(rule_tuple=("ssen4>", "s1t.", "ylb1>", "yl2>"))
        expected = {
            "ness": "nest",
            "goodness": "good",
            "possibly": "possibl",
            "really": "real",
            "cats": "catt",
        }
        assert {word: stemmer.stem(word) for word in expected} == expected
