from unittest.mock import patch

import pytest

from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet_ic
from nltk.corpus.reader.wordnet import (
    Synset,
    WordNetError,
    information_content,
    lcs_ic,
)
from nltk.data import FileSystemPathPointer


@pytest.fixture(scope="module")
def shared_direct_counts():
    """Parse cntlist.rev once for the test module."""
    return wn.get_direct_counts()


@pytest.fixture(scope="module")
def shared_ic(shared_direct_counts):
    """Compute noun and verb set-based IC once for the test module."""
    return wn.compute_ic_set(direct_counts=shared_direct_counts, smoothing=1)


class TestDynamicWordNetIC:

    def test_get_direct_counts_structure(self, shared_direct_counts):
        assert set(shared_direct_counts.keys()) == {"n", "v"}
        assert isinstance(shared_direct_counts["n"], dict)
        assert isinstance(shared_direct_counts["v"], dict)

    def test_get_unit_counts_structure(self):
        subset = [wn.synset("dog.n.01"), wn.synset("cat.n.01")]
        with patch.object(
            wn,
            "all_synsets",
            side_effect=lambda pos=None, lang="eng": (
                subset if pos in (None, "n") else []
            ),
        ):
            unit_counts = wn.get_unit_counts()

        assert unit_counts == {"n": {subset[0]: 1, subset[1]: 1}, "v": {}}

    def test_compute_ic_set_root_and_total(self, shared_direct_counts, shared_ic):
        for p in ("n", "v"):
            assert 0 in shared_ic[p]
            expected_root = sum(
                shared_ic[p][ss.offset()]
                for ss in wn.all_synsets(p)
                if not ss._broader()
            )
            assert shared_ic[p][0] == expected_root
        # Nouns have a single root, so the root sum equals the unique total
        assert shared_ic["n"][0] == sum(shared_direct_counts["n"].values()) + 1

    def test_lcs_ic_valid_pair(self, shared_ic):
        dog = wn.synset("dog.n.01")
        cat = wn.synset("cat.n.01")
        lcs_node, lcs_score = lcs_ic(dog, cat, shared_ic)

        assert lcs_node is not None
        assert lcs_node in dog.common_hypernyms(cat)
        assert lcs_score > 0.0

    def test_lcs_ic_disjoint_returns_none(self, shared_ic):
        dog = wn.synset("dog.n.01")
        run = wn.synset("run.v.01")
        lcs_node, lcs_score = lcs_ic(dog, run, shared_ic)

        assert lcs_node is None
        assert lcs_score == 0.0

    def test_lcs_ic_rejects_non_noun_verb(self, shared_ic):
        dog = wn.synset("dog.n.01")
        adj = next(s for s in wn.all_synsets("a") if s.pos() == "a")
        sat = next(wn.all_synsets("s"))

        for s1, s2 in ((adj, adj), (sat, sat), (dog, adj), (sat, dog)):
            with pytest.raises(
                WordNetError, match="only supported for nouns and verbs"
            ):
                lcs_ic(s1, s2, shared_ic)

    def test_export_ic_dat_file_creation(self, shared_ic, tmp_path):
        export_file = tmp_path / "test_wordnet_ic.dat"
        wn.export_ic_dat(shared_ic, str(export_file))

        assert export_file.exists()
        assert export_file.read_text(encoding="utf-8").startswith("wnver::")

    def test_export_ic_dat_roundtrip(self, shared_ic, tmp_path):
        """Verify exported IC structures preserve normalization totals and IC scores after reload."""
        export_file = tmp_path / "test_wordnet_ic.dat"
        wn.export_ic_dat(shared_ic, str(export_file))

        with patch.object(wordnet_ic, "_root", FileSystemPathPointer(tmp_path)):
            reloaded_ic = wordnet_ic.ic("test_wordnet_ic.dat")

        # 1. Check virtual root normalization parity for nouns and verbs
        assert reloaded_ic["n"][0] == shared_ic["n"][0]
        assert reloaded_ic["v"][0] == shared_ic["v"][0]

        # 2. Check IC calculation parity on sample noun and verb synsets
        for name in ("dog.n.01", "run.v.01"):
            ss = wn.synset(name)
            val_orig = information_content(ss, shared_ic)
            val_reloaded = information_content(ss, reloaded_ic)
            assert abs(val_orig - val_reloaded) < 1e-9

    def test_compute_ic_legacy_roundtrip(self, shared_direct_counts, tmp_path):
        """Verify compute_ic_legacy root normalization and roundtrip reload integrity."""
        legacy_ic = wn.compute_ic_legacy(
            direct_counts=shared_direct_counts, smoothing=1
        )
        export_file = tmp_path / "test_legacy_ic.dat"
        wn.export_ic_dat(legacy_ic, str(export_file))

        with patch.object(wordnet_ic, "_root", FileSystemPathPointer(tmp_path)):
            reloaded_ic = wordnet_ic.ic("test_legacy_ic.dat")

        # Virtual root normalization totals match after roundtrip
        assert legacy_ic["n"][0] == reloaded_ic["n"][0]
        assert legacy_ic["v"][0] == reloaded_ic["v"][0]

        # Taxonomy root yields non-negative Information Content
        entity = wn.synset("entity.n.01")
        assert information_content(entity, legacy_ic) >= 0.0

    def test_compute_ic_set_and_legacy_diamond(self):
        """Verify set vs. legacy diamond propagation, unit counts, and accumulate=1."""
        subset = [
            wn.synset(name)
            for name in (
                "entity.n.01",
                "physical_entity.n.01",
                "abstraction.n.06",
                "object.n.01",
                "attribute.n.02",
                "location.n.01",
                "shape.n.02",
                "amorphous_shape.n.01",
                "space.n.02",
            )
        ]
        subset_set = set(subset)
        entity = wn.synset("entity.n.01")
        space = wn.synset("space.n.02")
        mock_direct = {"n": {space: 10}, "v": {}}
        orig_narrower = Synset._narrower

        with (
            patch.object(
                wn,
                "all_synsets",
                side_effect=lambda pos=None, lang="eng": (
                    subset if pos in (None, "n") else []
                ),
            ),
            patch.object(
                Synset,
                "_narrower",
                lambda self: [h for h in orig_narrower(self) if h in subset_set],
            ),
        ):
            unit_counts = wn.get_unit_counts()
            ext_set = wn.compute_ic_set(direct_counts=mock_direct)
            ext_leg = wn.compute_ic_legacy(direct_counts=mock_direct)
            int_set = wn.compute_ic_set(direct_counts=unit_counts)
            int_leg = wn.compute_ic_legacy(direct_counts=unit_counts)
            a1_set = wn.compute_ic_set(direct_counts=mock_direct, accumulate=1)
            a1_leg = wn.compute_ic_legacy(direct_counts=mock_direct, accumulate=1)

        # Set closure deduplicates diamond paths; legacy sums across both branches
        assert ext_set["n"][entity.offset()] == 10
        assert ext_leg["n"][entity.offset()] == 20
        assert int_set["n"][entity.offset()] == len(subset)
        assert int_leg["n"][entity.offset()] == len(subset) + 1
        assert ext_set["v"][0] == 0

        # Pre-accumulated +1 equals base propagation + intrinsic propagation
        assert a1_set["n"][entity.offset()] == (
            ext_set["n"][entity.offset()] + int_set["n"][entity.offset()]
        )
        assert a1_leg["n"][entity.offset()] == (
            ext_leg["n"][entity.offset()] + int_leg["n"][entity.offset()]
        )

    def test_get_unit_counts_lang_propagates_with_full_taxonomy(self):
        """Verify sparse lang-filtered unit counts still normalize over full-taxonomy roots."""
        subset = [
            wn.synset(name)
            for name in (
                "entity.n.01",
                "physical_entity.n.01",
                "abstraction.n.06",
                "object.n.01",
                "attribute.n.02",
                "location.n.01",
                "shape.n.02",
                "amorphous_shape.n.01",
                "space.n.02",
            )
        ]
        subset_set = set(subset)
        entity = wn.synset("entity.n.01")
        space = wn.synset("space.n.02")
        orig_narrower = Synset._narrower

        def _fake_all_synsets(pos=None, lang="eng"):
            if pos not in (None, "n"):
                return []
            return subset if lang == "eng" else [space]

        with (
            patch.object(wn, "all_synsets", side_effect=_fake_all_synsets),
            patch.object(
                Synset,
                "_narrower",
                lambda self: [h for h in orig_narrower(self) if h in subset_set],
            ),
        ):
            unit_counts = wn.get_unit_counts(lang="dan")
            set_ic = wn.compute_ic_set(direct_counts=unit_counts)
            leg_ic = wn.compute_ic_legacy(direct_counts=unit_counts)

        assert unit_counts == {"n": {space: 1}, "v": {}}
        assert set_ic["n"][0] == 1
        assert set_ic["n"][entity.offset()] == 1
        assert leg_ic["n"][0] == 2
        assert leg_ic["n"][entity.offset()] == 2
        assert information_content(space, set_ic) == 0.0

    def test_compute_ic_legacy_cycle_warns(self):
        """Verify cycle detection emits a UserWarning once per cycle node and sorts deterministically."""

        class _Node:
            def __init__(self, name, offset):
                self._name = name
                self._offset = offset
                self.hypos = []
                self.hypers = []

            def name(self):
                return self._name

            def offset(self):
                return self._offset

            def _narrower(self):
                return self.hypos

            def _broader(self):
                return self.hypers

        root, a, b = _Node("root.v.01", 1), _Node("a.v.01", 2), _Node("b.v.01", 3)
        root.hypos = [a, b]
        a.hypers, b.hypers = [root, b], [root, a]
        a.hypos, b.hypos = [b], [a]
        direct = {"n": {}, "v": {a: 1, b: 2}}

        with (
            patch.object(
                wn,
                "all_synsets",
                side_effect=lambda pos=None, lang="eng": (
                    [b, a, root] if pos == "v" else []
                ),
            ),
            pytest.warns(UserWarning, match=r"Cycle detected at a\.v\.01"),
        ):
            ic = wn.compute_ic_legacy(direct_counts=direct)

        assert ic["v"][root.offset()] == 5
        assert ic["v"][0] == 5
