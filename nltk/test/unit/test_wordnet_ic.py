from unittest.mock import patch

import pytest

from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet_ic
from nltk.corpus.reader.wordnet import Synset, information_content, lcs_ic
from nltk.data import FileSystemPathPointer


@pytest.fixture(scope="module")
def shared_direct_counts():
    """Parse cntlist.rev once for the test module."""
    return wn.get_direct_counts(pos=("n",))


@pytest.fixture(scope="module")
def shared_ic(shared_direct_counts):
    """Compute noun set-based IC once for the test module."""
    return wn.compute_ic_set(
        direct_counts=shared_direct_counts, pos=("n",), smoothing=1
    )


class TestDynamicWordNetIC:

    def test_get_direct_counts_structure(self, shared_direct_counts):
        assert "n" in shared_direct_counts
        assert isinstance(shared_direct_counts["n"], dict)

    def test_get_unit_counts_structure(self):
        subset = [wn.synset("dog.n.01"), wn.synset("cat.n.01")]
        with patch.object(wn, "all_synsets", return_value=subset):
            unit_counts = wn.get_unit_counts(pos="n")

        assert unit_counts == {"n": {subset[0]: 1, subset[1]: 1}}

    def test_compute_ic_set_root_and_total(self, shared_direct_counts, shared_ic):
        assert 0 in shared_ic["n"]
        expected_root = sum(shared_direct_counts["n"].values()) + 1
        assert shared_ic["n"][0] == expected_root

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

        # 1. Check virtual root normalization parity
        assert reloaded_ic["n"][0] == shared_ic["n"][0]

        # 2. Check IC calculation parity on sample synset
        dog = wn.synset("dog.n.01")
        val_orig = information_content(dog, shared_ic)
        val_reloaded = information_content(dog, reloaded_ic)
        assert abs(val_orig - val_reloaded) < 1e-9

    def test_compute_ic_legacy_roundtrip(self, shared_direct_counts, tmp_path):
        """Verify compute_ic_legacy root normalization and roundtrip reload integrity."""
        legacy_ic = wn.compute_ic_legacy(
            direct_counts=shared_direct_counts, pos=("n",), smoothing=1
        )
        export_file = tmp_path / "test_legacy_ic.dat"
        wn.export_ic_dat(legacy_ic, str(export_file))

        with patch.object(wordnet_ic, "_root", FileSystemPathPointer(tmp_path)):
            reloaded_ic = wordnet_ic.ic("test_legacy_ic.dat")

        # Virtual root normalization total matches after roundtrip
        assert legacy_ic["n"][0] == reloaded_ic["n"][0]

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
        mock_direct = {"n": {space: 10}}
        orig_narrower = Synset._narrower

        with (
            patch.object(wn, "all_synsets", return_value=subset),
            patch.object(
                Synset,
                "_narrower",
                lambda self: [h for h in orig_narrower(self) if h in subset_set],
            ),
        ):
            unit_counts = wn.get_unit_counts(pos="n")
            ext_set = wn.compute_ic_set(direct_counts=mock_direct, pos="n")
            ext_leg = wn.compute_ic_legacy(direct_counts=mock_direct, pos="n")
            int_set = wn.compute_ic_set(direct_counts=unit_counts, pos="n")
            int_leg = wn.compute_ic_legacy(direct_counts=unit_counts, pos="n")
            a1_set = wn.compute_ic_set(direct_counts=mock_direct, pos="n", accumulate=1)
            a1_leg = wn.compute_ic_legacy(
                direct_counts=mock_direct, pos="n", accumulate=1
            )

        # Set closure deduplicates diamond paths; legacy sums across both branches
        assert ext_set["n"][entity.offset()] == 10
        assert ext_leg["n"][entity.offset()] == 20
        assert int_set["n"][entity.offset()] == len(subset)
        assert int_leg["n"][entity.offset()] == len(subset) + 1

        # Pre-accumulated +1 equals base propagation + intrinsic propagation
        assert a1_set["n"][entity.offset()] == (
            ext_set["n"][entity.offset()] + int_set["n"][entity.offset()]
        )
        assert a1_leg["n"][entity.offset()] == (
            ext_leg["n"][entity.offset()] + int_leg["n"][entity.offset()]
        )
