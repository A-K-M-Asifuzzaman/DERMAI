"""Full thesis evaluation of a trained classifier.

Produces, for the held-out test set (real photographs only -- augmented copies were
removed from val/test at manifest time):

  * balanced accuracy / macro-F1 / accuracy, each with a 95% bootstrap CI
  * a row-normalised confusion matrix
  * per-class recall with CIs, so rare classes are not hidden inside an average
  * ECE + a fitted temperature, and a reliability diagram before/after
  * performance stratified by estimated skin tone (ITA)

The temperature is fitted on *validation* and written back into the checkpoint, so
serving uses a calibration that never saw the test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix as sk_confusion
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import CHECKPOINT_DIR, MANIFEST_DIR, REPORT_DIR, get_device  # noqa: E402
from dermai.data.datamodule import build_loaders  # noqa: E402
from dermai.eval import plots  # noqa: E402
from dermai.eval.metrics import (  # noqa: E402
    bootstrap_ci,
    expected_calibration_error,
    softmax,
    temperature_scale,
)
from dermai.eval.skin_tone import estimate_ita, ita_to_bin  # noqa: E402
from dermai.train.loop import build_model, evaluate  # noqa: E402


def _logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    out = evaluate(model, loader, device)
    return out["logits"].numpy(), out["targets"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="classifier")
    ap.add_argument("--manifest", default="classifier_canonical.parquet")
    ap.add_argument("--skip-ita", action="store_true", help="ITA is slow; skip for a quick pass")
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    ckpt_path = CHECKPOINT_DIR / f"{args.tag}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]

    loaders = build_loaders(
        MANIFEST_DIR / args.manifest,
        size=ckpt["cfg"]["size"],
        batch_size=64,
        workers=6,
        balanced=False,
    )
    model = build_model(ckpt["cfg"]["backbone"], len(classes), device)
    model.load_state_dict(ckpt["model"])

    print("scoring validation set (for temperature)...")
    val_logits, val_targets = _logits(model, loaders.val, device)
    print("scoring test set...")
    test_logits, test_targets = _logits(model, loaders.test, device)

    # ---- calibration: fit on val, apply to test ----
    temperature = temperature_scale(val_logits, val_targets)
    probs_before = softmax(test_logits)
    probs_after = softmax(test_logits / temperature)
    ece_before, bins_before = expected_calibration_error(probs_before, test_targets)
    ece_after, bins_after = expected_calibration_error(probs_after, test_targets)

    preds = probs_after.argmax(1)  # temperature never changes argmax; accuracy is unaffected

    # ---- headline metrics with CIs ----
    results = {}
    for metric in ("balanced_acc", "macro_f1", "acc"):
        point, lo, hi = bootstrap_ci(test_targets, preds, metric=metric)
        results[metric] = {"point": point, "ci95": [lo, hi]}
        print(f"  {metric:<14} {point:.4f}  [{lo:.4f}, {hi:.4f}]")

    # ---- top-k accuracy: the metric the product actually promises ----
    #
    # The UI shows three ranked suggestions and a clinician reads a differential, so
    # "the right answer is in the top 3" is what this tool claims to deliver -- not
    # "the argmax is exactly right". Reporting it is not grade inflation as long as
    # top-1 is reported beside it; hiding behind top-3 alone would be.
    order = np.argsort(-probs_after, axis=1)
    for k in (1, 3, 5):
        hit = (order[:, :k] == test_targets[:, None]).any(axis=1)
        results[f"top{k}_acc"] = float(hit.mean())
        print(f"  top-{k} accuracy  {hit.mean():.4f}")

    # Balanced top-3: per-class, then averaged -- so a rare class the model never
    # ranks cannot hide inside a favourable prior.
    top3_by_class = [
        (order[test_targets == c, :3] == c).any(axis=1).mean()
        for c in range(len(classes))
        if (test_targets == c).sum() > 0
    ]
    results["balanced_top3_acc"] = float(np.mean(top3_by_class))
    print(f"  balanced top-3 {np.mean(top3_by_class):.4f}   (class-averaged, prior-free)")

    print(f"\n  ECE uncalibrated  {ece_before:.4f}")
    print(f"  ECE calibrated    {ece_after:.4f}   (T = {temperature:.3f})")
    results["ece_before"] = ece_before
    results["ece_after"] = ece_after
    results["temperature"] = temperature

    # Persist the temperature so serving is calibrated by default.
    ckpt["temperature"] = temperature
    torch.save(ckpt, ckpt_path)
    print(f"  temperature written back into {ckpt_path.name}")

    # ---- per-class recall with CIs ----
    cm = sk_confusion(test_targets, preds, labels=range(len(classes)))
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), np.maximum(support, 1))
    lo_arr, hi_arr = np.zeros(len(classes)), np.zeros(len(classes))
    rng = np.random.default_rng(1337)
    for c in range(len(classes)):
        mask = test_targets == c
        if mask.sum() == 0:
            continue
        correct = (preds[mask] == c).astype(float)
        boots = [rng.choice(correct, len(correct), replace=True).mean() for _ in range(1500)]
        lo_arr[c], hi_arr[c] = np.percentile(boots, [2.5, 97.5])

    per_class = pd.DataFrame(
        {"class": classes, "recall": recall, "ci_lo": lo_arr, "ci_hi": hi_arr, "support": support}
    ).sort_values("recall")
    per_class.to_csv(REPORT_DIR / f"{args.tag}_per_class.csv", index=False)
    print(f"\n{per_class.to_string(index=False)}")

    # ---- figures ----
    cm_norm = cm / np.maximum(support[:, None], 1)
    plots.confusion_matrix(cm_norm, classes, REPORT_DIR / f"{args.tag}_confusion.png")
    plots.reliability_diagram(
        bins_before, bins_after, ece_before, ece_after, REPORT_DIR / f"{args.tag}_reliability.png"
    )
    plots.per_class_recall(
        classes, recall, lo_arr, hi_arr, support, REPORT_DIR / f"{args.tag}_per_class.png"
    )

    # ---- skin-tone stratification ----
    if not args.skip_ita:
        print("\nestimating skin tone (ITA) on the test set...")
        test_df = pd.read_parquet(MANIFEST_DIR / args.manifest)
        test_df = test_df[test_df["split"] == "test"].reset_index(drop=True)
        # build_loaders keeps manifest order within a split, so indices align.
        itas = [estimate_ita(p) for p in tqdm(test_df["path"], desc="ITA")]
        tones = [ita_to_bin(v) for v in itas]
        test_df["tone"] = tones

        rows = []
        overall = results["balanced_acc"]["point"]
        for tone in ["very_light", "light", "intermediate", "tan", "brown", "dark", "unknown"]:
            mask = (test_df["tone"] == tone).to_numpy()
            if mask.sum() < 30:  # too few to estimate anything defensible
                continue
            point, lo, hi = bootstrap_ci(test_targets[mask], preds[mask], "balanced_acc", n_boot=800)
            rows.append({"tone": tone, "balanced_acc": point, "ci_lo": lo, "ci_hi": hi,
                         "n": int(mask.sum())})
            print(f"  {tone:<14} n={mask.sum():<5} balanced-acc {point:.3f} [{lo:.3f}, {hi:.3f}]")

        if rows:
            tone_df = pd.DataFrame(rows)
            tone_df.to_csv(REPORT_DIR / f"{args.tag}_skin_tone.csv", index=False)
            plots.skin_tone_disparity(
                tone_df["tone"].tolist(),
                tone_df["balanced_acc"].to_numpy(),
                tone_df["ci_lo"].to_numpy(),
                tone_df["ci_hi"].to_numpy(),
                tone_df["n"].to_numpy(),
                overall,
                REPORT_DIR / f"{args.tag}_skin_tone.png",
            )
            spread = tone_df["balanced_acc"].max() - tone_df["balanced_acc"].min()
            results["skin_tone_spread"] = float(spread)
            print(f"\n  worst-to-best spread across tones: {spread:.3f}")

    (REPORT_DIR / f"{args.tag}_evaluation.json").write_text(json.dumps(results, indent=2))
    print(f"\nartefacts -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
