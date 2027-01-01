import unittest

import nltk
from nltk.grammar import CFG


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

    def test_complex(self):
        grammar = nltk.data.load("grammars/large_grammars/atis.cfg")
        self.assertFalse(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
        grammar = grammar.chomsky_normal_form(flexible=True)
        self.assertTrue(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())

    def test_distinct_punctuation_and_case_terminals_do_not_merge(self):
        from nltk.parse import ChartParser

        grammar = CFG.fromstring(
            """
            S -> Q A | D A | C
            Q -> N "?"
            D -> N "."
            N -> "n"
            A -> "yes" "!"
            C -> "The" N | "the" N
            """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())

        orig_parser = ChartParser(grammar)
        cnf_parser = ChartParser(cnf)
        for sent in (
            ["n", "!", "yes", "?"],
            ["n", ".", "yes", "?"],
            ["n", "?", "yes", "!"],
            ["n", ".", "yes", "!"],
            ["The", "n"],
            ["the", "n"],
        ):
            self.assertEqual(
                bool(list(orig_parser.parse(sent))),
                bool(list(cnf_parser.parse(sent))),
                f"Language mismatch on {sent}",
            )

    def test_long_rule_with_leading_terminal_does_not_crash(self):
        from nltk.parse import ChartParser

        grammar = CFG.fromstring(
            """
            S -> "a" B "c"
            B -> "b"
            """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())
        self.assertTrue(list(ChartParser(cnf).parse(["a", "b", "c"])))
        self.assertFalse(list(ChartParser(cnf).parse(["a", "b", "a"])))

    def test_no_collision_between_terminal_dummy_and_binarize_symbol(self):
        from nltk.parse import ChartParser

        grammar = CFG.fromstring(
            """
            S -> A "s"
            A -> A "a" S | "x"
            """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())
        orig_parser = ChartParser(grammar)
        cnf_parser = ChartParser(cnf)
        for sent in (
            ["x", "s"],
            ["x", "a", "x", "s", "s"],
            ["a", "s"],
            ["x", "a", "s"],
        ):
            self.assertEqual(
                bool(list(orig_parser.parse(sent))),
                bool(list(cnf_parser.parse(sent))),
                f"Language mismatch on {sent}",
            )

    def test_binarize_distinguishes_terminal_and_nonterminal_with_same_name(self):
        grammar = CFG.fromstring(
            """
            S -> A
            A -> B C D
            A -> 'B' E F
            B -> 'b'
            C -> 'c'
            D -> 'd'
            E -> 'e'
            F -> 'f'
            """
        )
        binarized = CFG.binarize(grammar)
        a_rhs_tails = {
            prod.rhs()[0]: prod.rhs()[1]
            for prod in binarized.productions(lhs=grammar.start().__class__("A"))
        }
        self.assertEqual(len(a_rhs_tails), 2)
        nt_tail = a_rhs_tails[grammar.start().__class__("B")]
        term_tail = a_rhs_tails["B"]
        self.assertNotEqual(nt_tail, term_tail)
