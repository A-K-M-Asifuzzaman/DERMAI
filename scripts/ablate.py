"""Ablation: isolate the contribution of each data-pipeline decision.

Each run changes exactly one variable against the same seed, backbone, schedule and
split assignment, so a difference is attributable. The comparisons that matter:

  raw-27        train on raw images, 27 raw folders      -- the naive baseline
  canon-27      canonicalised images, 27 raw folders     -- isolates canonicalisation
  canon-20      canonicalised images, merged taxonomy    -- isolates the merge
  canon-21      canonicalised + merged + Healthy         -- the shipped model

Expect canon-27 to score *lower* than raw-27. That is the point, not a regression:
the raw model was partly reading file provenance, and the probe showed exactly how
much (+32.7pp over the majority floor from metadata alone). Removing a shortcut
removes the score it was buying. The honest claim is that the canonical number
measures dermatology and the raw number did not.

Differences are tested with McNemar on the shared test rows -- the paired test,
since both models see identical images. Reporting two accuracies without it would
let a 0.4pp difference read as an improvement when it is noise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import REPORT_DIR  # noqa: E402
from dermai.eval.metrics import bootstrap_ci, mcnemar_test  # noqa: E402

RUNS = {
    "raw-27": "disease_raw27.parquet",
    "canon-27": "disease_raw27_canonical.parquet",
    "canon-20": "disease_merged_canonical.parquet",
    "canon-21": "classifier_canonical.parquet",
}


def train_one(tag: str, manifest: str, epochs: int, backbone: str) -> None:
    cmd = [
        "uv", "run", "python", "scripts/train_classifier.py",
        "--manifest", manifest, "--tag", f"abl_{tag}",
        "--epochs", str(epochs), "--backbone", backbone,
        "--batch-size", "32", "--workers", "6",
    ]
    print(f"\n{'=' * 70}\n{tag}  <-  {manifest}\n{'=' * 70}")
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6, help="shorter than the headline run: "
                    "the ablation compares deltas, and every arm is handicapped equally")
    ap.add_argument("--backbone", default="efficientnet_b0.ra_in1k")
    ap.add_argument("--only", nargs="*", help="subset of run names")
    ap.add_argument("--skip-train", action="store_true", help="just re-tabulate existing runs")
    args = ap.parse_args()

    runs = {k: v for k, v in RUNS.items() if not args.only or k in args.only}

    if not args.skip_train:
        for tag, manifest in runs.items():
            train_one(tag, manifest, args.epochs, args.backbone)

    rows, preds_by_tag = [], {}
    for tag in runs:
        npz = REPORT_DIR / f"abl_{tag}_test_logits.npz"
        if not npz.exists():
            print(f"  !! missing {npz.name}; skipping")
            continue
        d = np.load(npz, allow_pickle=True)
        logits, targets = d["logits"], d["targets"]
        preds = logits.argmax(1)
        preds_by_tag[tag] = (preds, targets)

        row: dict = {"run": tag, "classes": len(d["classes"]), "n_test": len(targets)}
        for metric in ("balanced_acc", "macro_f1"):
            point, lo, hi = bootstrap_ci(targets, preds, metric=metric, n_boot=1000)
            row[metric] = round(point, 4)
            row[f"{metric}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)

    table = pd.DataFrame(rows)
    print(f"\n{'=' * 70}\nABLATION\n{'=' * 70}")
    print(table.to_string(index=False))
    table.to_csv(REPORT_DIR / "ablation.csv", index=False)

    # McNemar only where the label spaces match -- comparing a 27-class model to a
    # 20-class one via a paired per-sample test is meaningless, since the merged
    # model cannot emit the labels the other one is scored on.
    print("\nMcNemar (paired, same test rows, same label space):")
    comparisons = [("raw-27", "canon-27")]
    for a, b in comparisons:
        if a not in preds_by_tag or b not in preds_by_tag:
            continue
        pa, ta = preds_by_tag[a]
        pb, tb = preds_by_tag[b]
        if len(ta) != len(tb) or not (ta == tb).all():
            print(f"  {a} vs {b}: test rows differ; skipping")
            continue
        out = mcnemar_test(ta, pa, pb)
        print(
            f"  {a} vs {b}: only-{a}-correct={out['n10']}, only-{b}-correct={out['n01']}, "
            f"p={out['p_value']:.2e}"
        )

    (REPORT_DIR / "ablation.json").write_text(json.dumps(rows, indent=2))
    print(f"\n-> {REPORT_DIR / 'ablation.csv'}")


if __name__ == "__main__":
    main()
