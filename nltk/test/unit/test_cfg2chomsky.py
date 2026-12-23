import unittest

import nltk
from nltk.grammar import CFG
from nltk.parse import ChartParser


class ChomskyNormalFormForCFGTest(unittest.TestCase):
    def test_simple(self):
        grammar = CFG.fromstring(
            """
          S -> NP VP
          PP -> P NP
          NP -> Det N | NP PP P
          VP -> V NP | VP PP
          VP -> Det
          Det -> 'a' | 'the'
          N -> 'dog' | 'cat'
          V -> 'chased' | 'sat'
          P -> 'on' | 'in'
        """
        )
        self.assertFalse(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
        grammar = grammar.chomsky_normal_form(flexible=True)
        self.assertTrue(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())

        grammar2 = CFG.fromstring(
            """
          S -> NP VP
          NP -> VP N P
          VP -> P
          N -> 'dog' | 'cat'
          P -> 'on' | 'in'
        """
        )
        self.assertFalse(grammar2.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar2.is_chomsky_normal_form())
        grammar2 = grammar2.chomsky_normal_form()
        self.assertTrue(grammar2.is_flexible_chomsky_normal_form())
        self.assertTrue(grammar2.is_chomsky_normal_form())

    def test_mixed_rules_before_binarize_and_unique_symbols(self):
        grammar = CFG.fromstring(
            """
            S -> "a" B "c"
            B -> "b"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())

        grammar = CFG.fromstring(
            """
            S -> Q A | D A
            Q -> N "?"
            D -> N "."
            N -> "n"
            A -> "yes" "!"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertEqual(list(ChartParser(cnf).parse("n ! yes ?".split())), [])
        self.assertEqual(list(ChartParser(cnf).parse("n ! yes .".split())), [])
        self.assertEqual(
            len(list(ChartParser(cnf).parse("n yes !".split()))), 0
        )

        grammar = CFG.fromstring(
            """
            S -> "The" | "the"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertEqual(len(list(ChartParser(cnf).parse(["The"]))), 1)
        self.assertEqual(len(list(ChartParser(cnf).parse(["the"]))), 1)

        grammar = CFG.fromstring(
            """
            A -> A "a" S
            S -> "s"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())

    def test_complex(self):
        grammar = nltk.data.load("grammars/large_grammars/atis.cfg")
        self.assertFalse(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
        grammar = grammar.chomsky_normal_form(flexible=True)
        self.assertTrue(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
