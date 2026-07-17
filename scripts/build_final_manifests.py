"""Assemble the final training corpora, with the curated Healthy class folded in.

Produces two manifests:

  gate_v2_canonical.parquet
      skin (diseased + healthy) vs non-skin. Carries a `subgroup` column so the
      sampler can give healthy skin equal footing with diseased skin inside the
      positive class -- without it the gate relearns "lesion = skin" and rejects
      healthy forearms, which is the bug the first gate shipped with.

  classifier_canonical.parquet
      The merged 20-class taxonomy plus Healthy = 21 classes. Healthy belongs here,
      not in a separate binary stage: a 3-stage cascade multiplies its error rates
      and a stage-2 mistake is unrecoverable, while a 21st class costs nothing and
      lets the softmax weigh "healthy" against every condition at once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR, ensure_dirs  # noqa: E402
from dermai.data.manifest import assert_no_group_leakage, audit  # noqa: E402

COLS = ["path", "label", "group", "is_aug", "width", "height", "bytes", "split"]


def main() -> None:
    ensure_dirs()
    disease = pd.read_parquet(MANIFEST_DIR / "disease_merged_canonical.parquet")
    healthy = pd.read_parquet(MANIFEST_DIR / "healthy_canonical.parquet")
    gate = pd.read_parquet(MANIFEST_DIR / "gate_canonical.parquet")

    # ---- classifier: 20 merged conditions + Healthy ----
    clf = pd.concat([disease[COLS], healthy[COLS]], ignore_index=True)
    assert_no_group_leakage(clf)
    clf.to_parquet(MANIFEST_DIR / "classifier_canonical.parquet", index=False)

    print(f"=== classifier corpus: {clf['label'].nunique()} classes ===")
    print(audit(clf).to_string(index=False))

    # ---- gate v2: healthy skin joins the positive class ----
    gate = gate[COLS].copy()
    gate["subgroup"] = gate["label"].map({"skin": "skin_diseased", "non-skin": "non-skin"})

    healthy_gate = healthy[COLS].copy()
    healthy_gate["label"] = "skin"
    healthy_gate["subgroup"] = "skin_healthy"
    # Namespace the group keys: these rows also live in the classifier manifest under
    # "Healthy/...", and the gate must not accidentally share identity keys with it.
    healthy_gate["group"] = "gate_healthy/" + healthy_gate["group"].str.split("/").str[-1]

    gate_v2 = pd.concat([gate, healthy_gate], ignore_index=True)
    assert_no_group_leakage(gate_v2)
    gate_v2.to_parquet(MANIFEST_DIR / "gate_v2_canonical.parquet", index=False)

    print("\n=== gate v2 corpus ===")
    print(gate_v2.groupby(["subgroup", "split"]).size().unstack(fill_value=0).to_string())
    print(
        f"\nhealthy is {len(healthy_gate) / (gate_v2['label'] == 'skin').sum():.1%} of the "
        f"positive class by count -- the subgroup sampler raises it to ~50% by exposure."
    )
    print(f"\nmanifests -> {MANIFEST_DIR}")


if __name__ == "__main__":
    main()
