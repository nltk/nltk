# Natural Language Toolkit: Tokenizers
#
# Copyright (C) 2001-2026 NLTK Project
# Author: Christopher Hench <chris.l.hench@gmail.com>
#         Alex Estes
# URL: <https://www.nltk.org>
# For license information, see LICENSE.TXT

"""
The Sonority Sequencing Principle (SSP) is a language agnostic algorithm proposed
by Otto Jesperson in 1904. The sonorous quality of a phoneme is judged by the
openness of the lips. Syllable breaks occur before troughs in sonority. For more
on the SSP see Selkirk (1984).

The default implementation uses the English alphabet, but the `sonority_hiearchy`
can be modified to IPA or any other alphabet for the use-case. The SSP is a
universal syllabification algorithm, but that does not mean it performs equally
across languages. Bartlett et al. (2009) is a good benchmark for English accuracy
if utilizing IPA (pg. 311).

Importantly, if a custom hierarchy is supplied and vowels span across more than
one level, they should be given separately to the `vowels` class attribute.

References:

- Otto Jespersen. 1904. Lehrbuch der Phonetik.
  Leipzig, Teubner. Chapter 13, Silbe, pp. 185-203.
- Elisabeth Selkirk. 1984. On the major class features and syllable theory.
  In Aronoff & Oehrle (eds.) Language Sound Structure: Studies in Phonology.
  Cambridge, MIT Press. pp. 107-136.
- Susan Bartlett, et al. 2009. On the Syllabification of Phonemes.
  In HLT-NAACL. pp. 308-316.
"""

import warnings
from string import punctuation

from nltk import redos
from nltk.termsec import sanitize_terminal
from nltk.tokenize.api import TokenizerI
from nltk.util import ngrams

# Upper bound on distinct fallback "vowel" characters accumulated across tokens.
# assign_values() treats every unknown char as a vowel and remembers it on the
# instance; without a cap an attacker-controlled stream of distinct codepoints
# grows self.vowels without limit until the joined pattern trips redos's
# MAX_PATTERN_LENGTH refusal. Far above any real phoneme inventory (< 100).
_MAX_VOWEL_CHARS = 1024


class SyllableTokenizer(TokenizerI):
    """
    Syllabifies words based on the Sonority Sequencing Principle (SSP).

        >>> from nltk.tokenize import SyllableTokenizer
        >>> from nltk import word_tokenize
        >>> SSP = SyllableTokenizer()
        >>> SSP.tokenize('justification')
        ['jus', 'ti', 'fi', 'ca', 'tion']
        >>> text = "This is a foobar-like sentence."
        >>> [SSP.tokenize(token) for token in word_tokenize(text)]
        [['This'], ['is'], ['a'], ['foo', 'bar', '-', 'li', 'ke'], ['sen', 'ten', 'ce'], ['.']]
    """

    def __init__(self, lang="en", sonority_hierarchy=False):
        """
        :param lang: Language parameter, default is English, 'en'
        :type lang: str
        :param sonority_hierarchy: Sonority hierarchy according to the
                                   Sonority Sequencing Principle.
        :type sonority_hierarchy: list(str)
        """
        # Sonority hierarchy should be provided in descending order.
        # If vowels are spread across multiple levels, they should be
        # passed assigned self.vowels var together, otherwise should be
        # placed in first index of hierarchy.
        if not sonority_hierarchy and lang == "en":
            sonority_hierarchy = [
                "aeiouy",  # vowels.
                "lmnrw",  # nasals.
                "zvsf",  # fricatives.
                "bcdgtkpqxhj",  # stops.
            ]

        # phoneme_map gives upper case letters the sonority of their lower
        # case form, so upper case vowels count as vowels too.
        vowels = sonority_hierarchy[0]
        self.vowels = "".join(dict.fromkeys(vowels + vowels.upper()))
        self.phoneme_map = {}
        for i, level in enumerate(sonority_hierarchy):
            for c in level:
                sonority_level = len(sonority_hierarchy) - i
                self.phoneme_map[c] = sonority_level
                self.phoneme_map[c.upper()] = sonority_level

    def assign_values(self, token):
        """
        Assigns each phoneme its value from the sonority hierarchy.
        Note: Sentence/text has to be tokenized first.

        :param token: Single word or token
        :type token: str
        :return: List of tuples, first element is character/phoneme and
                 second is the soronity value.
        :rtype: list(tuple(str, int))
        """
        syllables_values = []
        for c in token:
            try:
                syllables_values.append((c, self.phoneme_map[c]))
            except KeyError:
                if c not in "0123456789" and c not in punctuation:
                    warnings.warn(
                        "Character not defined in sonority_hierarchy,"
                        " assigning as vowel: '{}'".format(sanitize_terminal(c))
                    )
                    syllables_values.append((c, max(self.phoneme_map.values())))
                    # Remember the char as a vowel, but stop growing the set past
                    # the cap so the pattern built from it in validate_syllables
                    # stays bounded (CWE-400 / CWE-407).
                    if c not in self.vowels and len(self.vowels) < _MAX_VOWEL_CHARS:
                        self.vowels += c
                else:  # If it's a punctuation or numbers, assign -1.
                    syllables_values.append((c, -1))
        return syllables_values

    def validate_syllables(self, syllable_list):
        """
        Ensures each syllable has at least one vowel.
        If the following syllable doesn't have vowel, add it to the current one.

        :param syllable_list: Single word or token broken up into syllables.
        :type syllable_list: list(str)
        :return: Single word or token broken up into syllables
                 (with added syllables if necessary)
        :rtype: list(str)
        """
        valid_syllables = []
        front = ""
        vowel_source = "|".join(self.vowels)
        vowel_pattern = redos.compile(vowel_source)  # bounds compile + match time
        for i, syllable in enumerate(syllable_list):
            if syllable in punctuation:
                valid_syllables.append(syllable)
                continue
            if not vowel_pattern.search(syllable):
                if len(valid_syllables) == 0:
                    front += syllable
                else:
                    # Merge the vowelless syllable into the previous one in
                    # place. The original ``valid_syllables[:-1] + [...]`` rebuilt
                    # the whole list every time, so a token that produced many
                    # vowelless syllables cost O(n^2) (CWE-407); this is O(1).
                    valid_syllables[-1] = valid_syllables[-1] + syllable
            else:
                if len(valid_syllables) == 0:
                    valid_syllables.append(front + syllable)
                else:
                    valid_syllables.append(syllable)

        return valid_syllables

    #: Maximum token length accepted by :meth:`tokenize`. A real word/token is
    #: short; syllabification is super-linear in token length, so a
    #: pathologically long single "token" would be a CPU DoS (CWE-407). Raise it
    #: if you genuinely need to syllabify very long tokens.
    MAX_TOKEN_LEN = 4096

    def tokenize(self, token):
        """
        Apply the SSP to return a list of syllables.
        Note: Sentence/text has to be tokenized first.

        :param token: Single word or token
        :type token: str
        :return syllable_list: Single word or token broken up into syllables.
        :rtype: list(str)
        """
        # if only one vowel return word. This path is O(n) (a few ``str.count``
        # scans), so it is safe for arbitrarily long low-vowel tokens (e.g. a
        # long digit run) and is checked before the length guard below.
        if sum(token.count(x) for x in self.vowels) <= 1:
            return [token]

        # The syllabification loop below is linear after the ``validate_syllables``
        # fix, but ``assign_values``/``ngrams`` still materialise per-character
        # structures, so a pathologically long single "token" is a memory/CPU
        # DoS (CWE-407). A real word/token is short; reject the oversized ones.
        if len(token) > self.MAX_TOKEN_LEN:
            raise ValueError(
                f"SyllableTokenizer: token length exceeds MAX_TOKEN_LEN "
                f"({self.MAX_TOKEN_LEN}); syllabification materialises per-"
                "character structures over the token (CWE-407). Raise "
                "MAX_TOKEN_LEN for longer tokens."
            )

        # assign values from hierarchy
        syllables_values = self.assign_values(token)

        syllable_list = []
        syllable = syllables_values[0][0]  # start syllable with first phoneme
        for trigram in ngrams(syllables_values, n=3):
            phonemes, values = zip(*trigram)
            # Sonority of previous, focal and following phoneme
            prev_value, focal_value, next_value = values
            # Focal phoneme.
            focal_phoneme = phonemes[1]

            # These cases trigger syllable break.
            if focal_value == -1:  # If it's a punctuation, just break.
                syllable_list.append(syllable)
                syllable_list.append(focal_phoneme)
                syllable = ""
            elif prev_value >= focal_value == next_value:
                syllable += focal_phoneme
                syllable_list.append(syllable)
                syllable = ""

            elif prev_value > focal_value < next_value:
                syllable_list.append(syllable)
                syllable = ""
                syllable += focal_phoneme

            # no syllable break
            else:
                syllable += focal_phoneme

        syllable += syllables_values[-1][0]  # append last phoneme
        syllable_list.append(syllable)

        return self.validate_syllables(syllable_list)
