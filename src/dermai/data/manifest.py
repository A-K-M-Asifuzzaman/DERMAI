"""Build leakage-safe manifests over the raw image tree.

The core problem this module exists to solve
--------------------------------------------
The vendor pre-augmented the dataset to force every class to exactly 2000 images.
An augmented file is named `aug_<n>_<base>.<ext>` and is a transform of `<base>.<ext>`:

    Acne/acne37.jpeg            <- real photo
    Acne/aug_1129_acne37.jpeg   <- rotation of the same photo
    Acne/aug_640_acne37.jpeg    <- another transform of the same photo

A naive random split scatters those three across train/val/test, so the model is
evaluated on transforms of images it memorised. Candidiasis has 275 real photos
inflated to 2000 (7.3x); a random split there reports ~97% accuracy that means nothing.

So: we assign a *group key* (the base image identity) to every file and split on
groups, never on files. Every copy of a photo lands on exactly one side of the split.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dermai.config import IMAGE_EXTS, SEED

# `aug_1129_acne37` -> `acne37`.  Ordered: the numbered form must be tried first.
_AUG_NUMBERED = re.compile(r"^aug_\d+_(?P<base>.+)$")
# `aug_non_skin_20624` -> `non_skin_20624` (non-skin half uses this shape).
_AUG_BARE = re.compile(r"^aug_(?P<base>.+)$")


def base_identity(stem: str) -> str:
    """Map a filename stem to the identity of the photo it derives from.

    Augmentations of one photo must collapse to one key. If the named base doesn't
    exist as a real file, the augmentations still group together under that key --
    which is what we want, since they still share a source image.
    """
    m = _AUG_NUMBERED.match(stem)
    if m:
        return m.group("base")
    m = _AUG_BARE.match(stem)
    if m:
        return m.group("base")
    return stem


def is_augmented(stem: str) -> bool:
    return stem.startswith("aug_")


@dataclass
class ScanResult:
    frame: pd.DataFrame
    n_files: int
    n_groups: int


def scan_tree(root: Path, label_depth: int = 1) -> ScanResult:
    """Walk an image tree and record (path, label, group, is_aug) per file.

    `label_depth=1` means the label is the directory directly under `root`.
    """
    rows: list[dict] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(root)
        if len(rel.parts) <= label_depth:
            continue
        label = rel.parts[label_depth - 1]
        stem = path.stem
        rows.append(
            {
                "path": str(path),
                "label": label,
                # Group keys are namespaced per-label: identical stems in different
                # classes are different photos and must not be merged.
                "group": f"{label}/{base_identity(stem)}",
                "is_aug": is_augmented(stem),
            }
        )
    frame = pd.DataFrame(rows)
    return ScanResult(frame=frame, n_files=len(frame), n_groups=frame["group"].nunique())


def grouped_split(
    frame: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Assign each row a split, keeping every group wholly within one split.

    Splitting is stratified by label: we shuffle each label's groups independently
    and cut them by fraction, so rare classes keep representation in val/test.
    Fractions are over *groups* (real photos), not files -- the honest denominator.
    """
    rng = __import__("random").Random(seed)
    assignment: dict[str, str] = {}

    groups_by_label: dict[str, list[str]] = defaultdict(list)
    for label, group in frame[["label", "group"]].drop_duplicates().itertuples(index=False):
        groups_by_label[label].append(group)

    for label, groups in groups_by_label.items():
        groups = sorted(groups)
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n >= 3 else 0
        for i, g in enumerate(groups):
            if i < n_test:
                assignment[g] = "test"
            elif i < n_test + n_val:
                assignment[g] = "val"
            else:
                assignment[g] = "train"

    out = frame.copy()
    out["split"] = out["group"].map(assignment)
    return out


def drop_augmented_from_eval(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove augmented files from val/test.

    Even with grouped splits, evaluating on synthetic rotations measures robustness
    to the vendor's augmentation pipeline, not real-world performance. Val and test
    must contain only real photographs. Training keeps the augmented copies.
    """
    mask = frame["is_aug"] & frame["split"].isin(["val", "test"])
    return frame.loc[~mask].reset_index(drop=True)


def audit(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-class summary of the manifest, and the leakage check that must pass."""
    rows = []
    for label, sub in frame.groupby("label"):
        rows.append(
            {
                "label": label,
                "real": int((~sub["is_aug"]).sum()),
                "aug": int(sub["is_aug"].sum()),
                "groups": sub["group"].nunique(),
                "train": int((sub["split"] == "train").sum()),
                "val": int((sub["split"] == "val").sum()),
                "test": int((sub["split"] == "test").sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("groups").reset_index(drop=True)


def assert_no_group_leakage(frame: pd.DataFrame) -> None:
    """Fail loudly if any group spans more than one split."""
    spread = frame.groupby("group")["split"].nunique()
    bad = spread[spread > 1]
    if len(bad):
        raise AssertionError(
            f"{len(bad)} groups span multiple splits -- augmentation leakage. "
            f"Examples: {list(bad.index[:5])}"
        )
