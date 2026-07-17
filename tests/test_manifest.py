"""Tests for the leakage-prevention logic.

These are the highest-stakes tests in the project. Every headline number depends
on augmented copies never straddling a split -- and that failure is silent. It
does not crash or warn; it just inflates test accuracy and invalidates the results.
So the invariant gets asserted directly rather than trusted.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dermai.data.manifest import (
    assert_no_group_leakage,
    base_identity,
    drop_augmented_from_eval,
    grouped_split,
    is_augmented,
)


class TestBaseIdentity:
    def test_plain_stem_is_its_own_identity(self):
        assert base_identity("acne37") == "acne37"

    def test_numbered_augmentation_maps_to_source(self):
        assert base_identity("aug_1129_acne37") == "acne37"
        assert base_identity("aug_640_acne219") == "acne219"

    def test_all_augmentations_of_one_photo_collapse_together(self):
        # The whole point: these three must share one group key.
        keys = {base_identity(s) for s in ("acne37", "aug_1129_acne37", "aug_640_acne37")}
        assert keys == {"acne37"}

    def test_bare_aug_prefix_maps_to_source(self):
        # The non-skin half uses `aug_non_skin_20624` rather than `aug_<n>_<base>`.
        assert base_identity("aug_non_skin_20624") == "non_skin_20624"

    def test_digits_in_base_name_are_not_mistaken_for_the_aug_index(self):
        assert base_identity("aug_5_eczema1003") == "eczema1003"

    def test_underscored_base_name_survives(self):
        assert base_identity("aug_280_actinic_keratosis78") == "actinic_keratosis78"

    def test_is_augmented(self):
        assert is_augmented("aug_1_x")
        assert not is_augmented("x")
        # A file merely containing "aug" is not an augmentation.
        assert not is_augmented("augmentin_rash12")


def _toy_frame() -> pd.DataFrame:
    """Two classes; each real photo has two augmented copies."""
    rows = []
    for label in ("Acne", "Eczema"):
        for i in range(20):
            base = f"{label.lower()}{i}"
            rows.append({"label": label, "group": f"{label}/{base}", "is_aug": False})
            for k in range(2):
                rows.append({"label": label, "group": f"{label}/{base}", "is_aug": True})
    df = pd.DataFrame(rows)
    df["path"] = [f"/fake/{i}.jpg" for i in range(len(df))]
    return df


class TestGroupedSplit:
    def test_no_group_spans_two_splits(self):
        out = grouped_split(_toy_frame())
        assert_no_group_leakage(out)  # raises on failure

    def test_every_row_is_assigned(self):
        out = grouped_split(_toy_frame())
        assert out["split"].notna().all()
        assert set(out["split"].unique()) <= {"train", "val", "test"}

    def test_each_class_is_represented_in_every_split(self):
        # Stratification matters: a rare class must not vanish from val/test.
        out = grouped_split(_toy_frame())
        for label in ("Acne", "Eczema"):
            splits = set(out[out["label"] == label]["split"].unique())
            assert splits == {"train", "val", "test"}, f"{label} missing from {splits}"

    def test_split_is_deterministic_for_a_seed(self):
        a = grouped_split(_toy_frame(), seed=42)
        b = grouped_split(_toy_frame(), seed=42)
        pd.testing.assert_series_equal(a["split"], b["split"])

    def test_different_seeds_give_different_assignments(self):
        a = grouped_split(_toy_frame(), seed=1)
        b = grouped_split(_toy_frame(), seed=2)
        assert not a["split"].equals(b["split"])

    def test_tiny_class_does_not_crash(self):
        df = pd.DataFrame(
            [{"label": "Rare", "group": "Rare/x", "is_aug": False, "path": "/f.jpg"}]
        )
        out = grouped_split(df)
        assert len(out) == 1

    def test_leakage_detector_actually_catches_leakage(self):
        # Guard against a vacuous assert_no_group_leakage that never fires.
        out = grouped_split(_toy_frame())
        out.loc[out.index[0], "split"] = "train"
        out.loc[out.index[1], "split"] = "test"  # same group, two splits
        with pytest.raises(AssertionError, match="leakage"):
            assert_no_group_leakage(out)


class TestDropAugmentedFromEval:
    def test_val_and_test_contain_no_augmented_images(self):
        out = drop_augmented_from_eval(grouped_split(_toy_frame()))
        held_out = out[out["split"].isin(["val", "test"])]
        assert not held_out["is_aug"].any()

    def test_train_keeps_its_augmented_images(self):
        out = drop_augmented_from_eval(grouped_split(_toy_frame()))
        assert out[out["split"] == "train"]["is_aug"].any()
