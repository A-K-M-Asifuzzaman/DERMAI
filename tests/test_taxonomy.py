"""Tests for the taxonomy merge."""

from __future__ import annotations

import pandas as pd
import pytest

from dermai.data.taxonomy import DROPPED, MERGE_MAP, URGENCY, apply_merge, merged_labels


class TestMergeMap:
    def test_every_raw_folder_is_accounted_for(self):
        """No folder may be silently forgotten -- it must be mapped or explicitly dropped."""
        raw_folders = {
            "Acne", "Actinic_Keratosis", "Atopic Dermatitis", "Basal Cell Carcinoma",
            "Benign Keratosis-like Lesions", "Benign_tumors", "Bullous", "Candidiasis",
            "DrugEruption", "Eczema", "Infestations_Bites", "Lichen", "Lupus",
            "Melanocytic Nevi (NV)", "Melanoma", "Moles", "Psoriasis", "Rosacea",
            "Seborrh_Keratoses", "SkinCancer", "Sun_Sunlight_Damage", "Tinea",
            "Vascular_Tumors", "Vasculitis", "Vitiligo", "Warts", "malignant",
        }
        handled = set(MERGE_MAP) | set(DROPPED)
        assert raw_folders == handled, f"unhandled: {raw_folders ^ handled}"

    def test_dropped_folders_are_not_also_merged(self):
        assert not (set(DROPPED) & set(MERGE_MAP))

    def test_synonym_pairs_land_on_one_label(self):
        assert MERGE_MAP["Moles"] == MERGE_MAP["Melanocytic Nevi (NV)"]
        assert MERGE_MAP["malignant"] == MERGE_MAP["Melanoma"]
        assert MERGE_MAP["Seborrh_Keratoses"] == MERGE_MAP["Benign Keratosis-like Lesions"]
        assert MERGE_MAP["Atopic Dermatitis"] == MERGE_MAP["Eczema"]
        assert MERGE_MAP["Tinea"] == MERGE_MAP["Candidiasis"]

    def test_merge_reduces_to_twenty_classes(self):
        assert len(merged_labels()) == 20

    def test_every_merged_label_has_an_urgency(self):
        """The UI reads URGENCY for every prediction; a missing key is a crash in prod."""
        missing = set(merged_labels()) - set(URGENCY)
        assert not missing, f"no urgency for: {missing}"

    def test_malignant_classes_are_flagged_urgent(self):
        assert URGENCY["Melanoma"] == "urgent"
        assert URGENCY["Basal Cell Carcinoma"] == "urgent"


class TestApplyMerge:
    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": ["Moles", "Melanocytic Nevi (NV)", "SkinCancer", "Acne", "malignant"],
                "path": [f"/f{i}.jpg" for i in range(5)],
                "group": [f"g{i}" for i in range(5)],
                "is_aug": [False] * 5,
                "split": ["train"] * 5,
            }
        )

    def test_umbrella_folders_are_removed(self):
        out = apply_merge(self._frame())
        assert "SkinCancer" not in out["label"].values
        assert len(out) == 4

    def test_synonyms_collapse(self):
        out = apply_merge(self._frame())
        assert (out["label"] == "Melanocytic Nevus").sum() == 2

    def test_unknown_label_raises_rather_than_silently_nulling(self):
        df = self._frame()
        df.loc[0, "label"] = "SomethingNew"
        with pytest.raises(ValueError, match="MERGE_MAP"):
            apply_merge(df)


@pytest.fixture(scope="module")
def source_probe():
    """Load scripts/source_probe.py as a module.

    A fixture rather than an import inside one test: tests must not depend on each
    other's side effects, or running one in isolation fails for reasons unrelated
    to what it checks.
    """
    import importlib.util
    import pathlib as _p

    path = _p.Path(__file__).resolve().parents[1] / "scripts" / "source_probe.py"
    spec = importlib.util.spec_from_file_location("source_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSourceConfound:
    """Guard the source-confound documentation against silent drift.

    scripts/source_probe.py measured 93.4% balanced accuracy predicting the SOURCE
    dataset from pixels (majority floor 62.4%), because DermNet images carry a
    "(c)Dermnet.com" watermark and ISIC images are dermoscopic. The classes are
    therefore confounded with provenance, and CLASS_SOURCE records which is which.
    A class added without a recorded source silently escapes the confound analysis.
    """

    def test_every_class_has_a_recorded_source(self, source_probe):
        from dermai.data.taxonomy import merged_labels

        expected = set(merged_labels()) | {"Healthy"}
        missing = expected - set(source_probe.CLASS_SOURCE)
        assert not missing, f"no source recorded for: {missing}"

    def test_malignant_classes_are_source_pure_dermoscopic(self, source_probe):
        """The confound's whole point: the malignant classes are source-pure.

        If this stops being true, the write-up's explanation for Melanoma/BCC recall
        (0.969 / 0.967 -- far above every other class) no longer holds.
        """
        cs = source_probe.CLASS_SOURCE
        assert cs["Melanoma"] == "dermoscopic"
        assert cs["Basal Cell Carcinoma"] == "dermoscopic"
        assert cs["Eczema"] == "clinical"
        assert cs["Psoriasis"] == "clinical"

    def test_sources_are_from_the_known_set(self, source_probe):
        valid = {"dermoscopic", "clinical", "mixed", "curated"}
        unknown = set(source_probe.CLASS_SOURCE.values()) - valid
        assert not unknown, f"unrecognised source labels: {unknown}"
