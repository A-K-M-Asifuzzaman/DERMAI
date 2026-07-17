"""Scan the raw tree, record image metadata, and write leakage-safe manifests.

Also records pixel dimensions and file size per image, which the provenance probe
(scripts/provenance_probe.py) uses to measure how much class signal leaks from
source-dataset artefacts rather than skin pathology.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR, SKIN_NONSKIN_DIR, ensure_dirs  # noqa: E402
from dermai.data.manifest import (  # noqa: E402
    assert_no_group_leakage,
    audit,
    drop_augmented_from_eval,
    grouped_split,
    scan_tree,
)


def _probe_image(path: str) -> tuple[int, int, int]:
    """Read width/height from the header only (no full decode) plus file size."""
    try:
        with Image.open(path) as im:
            w, h = im.size
        return w, h, Path(path).stat().st_size
    except Exception:
        return -1, -1, -1


def add_image_meta(frame: pd.DataFrame) -> pd.DataFrame:
    paths = frame["path"].tolist()
    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(tqdm(ex.map(_probe_image, paths), total=len(paths), desc="probing"))
    frame = frame.copy()
    frame["width"] = [r[0] for r in results]
    frame["height"] = [r[1] for r in results]
    frame["bytes"] = [r[2] for r in results]
    return frame[frame["width"] > 0].reset_index(drop=True)


def main() -> None:
    ensure_dirs()

    # ---- Disease manifest: skin_nonskin/skin/<disease>/*.jpg ----
    print("scanning disease tree...")
    disease = scan_tree(SKIN_NONSKIN_DIR / "skin", label_depth=1)
    print(f"  {disease.n_files} files across {disease.n_groups} real photo groups")
    disease_df = add_image_meta(disease.frame)
    disease_df = grouped_split(disease_df)
    assert_no_group_leakage(disease_df)
    disease_df = drop_augmented_from_eval(disease_df)
    disease_df.to_parquet(MANIFEST_DIR / "disease_raw27.parquet", index=False)

    print("\n=== disease audit (raw 27 classes) ===")
    print(audit(disease_df).to_string(index=False))

    # ---- Gate manifest: skin_nonskin/{skin,non-skin} ----
    print("\nscanning gate tree...")
    gate = scan_tree(SKIN_NONSKIN_DIR, label_depth=1)
    print(f"  {gate.n_files} files across {gate.n_groups} groups")
    gate_df = add_image_meta(gate.frame)
    gate_df = grouped_split(gate_df)
    assert_no_group_leakage(gate_df)
    gate_df = drop_augmented_from_eval(gate_df)
    gate_df.to_parquet(MANIFEST_DIR / "gate.parquet", index=False)

    print("\n=== gate audit ===")
    print(audit(gate_df).to_string(index=False))
    print(f"\nmanifests written to {MANIFEST_DIR}")


if __name__ == "__main__":
    main()
