"""Collapse the canonical 27-class manifest into the merged clinical taxonomy."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR, ensure_dirs  # noqa: E402
from dermai.data.manifest import assert_no_group_leakage, audit  # noqa: E402
from dermai.data.taxonomy import DROPPED, MERGE_MAP, apply_merge  # noqa: E402


def main() -> None:
    ensure_dirs()
    src = MANIFEST_DIR / "disease_raw27_canonical.parquet"
    df = pd.read_parquet(src)

    n_before, real_before = len(df), int((~df["is_aug"]).sum())
    dropped_rows = df[df["label"].isin(DROPPED)]
    merged = apply_merge(df)

    # Merging renames labels, and group keys are namespaced by the *raw* label, so
    # two raw folders merging into one class keep distinct group keys. That is
    # correct -- they are genuinely different photos -- and the split assignment
    # made earlier still holds, but re-assert it rather than trust it.
    assert_no_group_leakage(merged)

    print(f"source: {src.name}")
    print(f"  {n_before} rows ({real_before} real) across {df['label'].nunique()} raw folders")
    print("\ndropped umbrella folders:")
    for folder, why in DROPPED.items():
        n = int((dropped_rows["label"] == folder).sum())
        n_real = int(((dropped_rows["label"] == folder) & ~dropped_rows["is_aug"]).sum())
        print(f"  {folder:<16} -{n:>5} rows ({n_real} real)  -- {why}")

    print("\nmerges applied:")
    reverse: dict[str, list[str]] = {}
    for raw, clean in MERGE_MAP.items():
        reverse.setdefault(clean, []).append(raw)
    for clean, raws in sorted(reverse.items()):
        if len(raws) > 1:
            print(f"  {' + '.join(raws)}  ->  {clean}")

    out = MANIFEST_DIR / "disease_merged_canonical.parquet"
    merged.to_parquet(out, index=False)

    print(f"\n=== merged taxonomy: {merged['label'].nunique()} classes ===")
    print(audit(merged).to_string(index=False))
    print(f"\n{len(merged)} rows ({int((~merged['is_aug']).sum())} real) -> {out}")


if __name__ == "__main__":
    main()
