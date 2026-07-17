"""Measure how much class signal leaks from source-dataset artefacts, not pathology.

Motivation
----------
Sampling image dimensions by class showed the 27 folders were assembled from
different source datasets, each with its own resolution fingerprint:

    malignant              100% 224x224     (ISIC benign/malignant, resized)
    Melanoma               100% 512x512     (a different ISIC export)
    Melanocytic Nevi (NV)  600x450 (75%)    (HAM10000 native export)
    Basal Cell Carcinoma   1024x1024 (85%)  (yet another export)
    SkinCancer, Moles ...  720x472/720x480  (DermNet scrape)

If provenance correlates with label, a CNN can score well by recognising *which
dataset an image came from* rather than what the skin shows -- and that shortcut
evaporates on a user's phone photo.

This probe quantifies the shortcut. It trains a classifier on metadata ONLY --
width, height, aspect ratio, file size, bytes-per-pixel -- with the pixels never
loaded. Any accuracy above chance is signal a real model could exploit without
ever looking at skin.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, top_k_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR, REPORT_DIR, SEED, ensure_dirs  # noqa: E402

FEATURES = ["width", "height", "aspect", "bytes", "bytes_per_pixel", "megapixels"]


def featurise(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["aspect"] = out["width"] / out["height"]
    out["megapixels"] = (out["width"] * out["height"]) / 1e6
    out["bytes_per_pixel"] = out["bytes"] / (out["width"] * out["height"])
    return out


def run(manifest: Path, name: str) -> None:
    df = featurise(pd.read_parquet(manifest))
    # Real photos only: augmented copies were re-encoded and carry the augmenter's
    # fingerprint rather than the source dataset's.
    df = df[~df["is_aug"]]

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED
    )
    clf.fit(train[FEATURES], train["label"])

    pred = clf.predict(test[FEATURES])
    proba = clf.predict_proba(test[FEATURES])
    acc = accuracy_score(test["label"], pred)
    n_classes = test["label"].nunique()
    top3 = (
        top_k_accuracy_score(test["label"], proba, k=3, labels=clf.classes_)
        if n_classes > 3
        else float("nan")
    )

    # Uniform chance (1/K) is the wrong yardstick on an imbalanced test set: always
    # guessing the largest class beats it without using any feature at all. The
    # honest floor is the majority-class rate, and the honest headline is balanced
    # accuracy, which is insensitive to the prior. Comparing against 1/K would
    # inflate the apparent shortcut and overstate the value of the fix.
    majority = test["label"].value_counts().iloc[0] / len(test)
    bal = balanced_accuracy_score(test["label"], pred)

    print(f"\n{'=' * 66}\nPROVENANCE PROBE -- {name}\n{'=' * 66}")
    print(f"metadata-only features: {FEATURES}")
    print("pixels loaded: NONE\n")
    print(f"  classes                {n_classes}")
    print(f"  uniform chance (1/K)   {1.0 / n_classes:6.1%}")
    print(f"  majority-class floor   {majority:6.1%}   <-- the baseline that matters")
    print(f"  probe accuracy         {acc:6.1%}   <-- from metadata alone")
    print(f"  probe top-3            {top3:6.1%}")
    print(f"  probe balanced-acc     {bal:6.1%}   (chance = {1.0 / n_classes:.1%})")
    print(f"  lift over majority     {acc - majority:+6.1%}")

    per_class = (
        pd.DataFrame({"label": test["label"].values, "correct": (pred == test["label"].values)})
        .groupby("label")["correct"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    per_class.columns = ["probe_acc", "n_test"]
    print("\n  most provenance-identifiable classes:")
    print(per_class.head(8).to_string())
    print("\n  least (pathology must do the work here):")
    print(per_class.tail(5).to_string())

    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(f"\n  feature importance:\n{imp.to_string()}")

    per_class.to_csv(REPORT_DIR / f"provenance_probe_{name}.csv")


def main() -> None:
    ensure_dirs()
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", action="store_true", help="probe the canonicalised corpus")
    ap.add_argument("--merged", action="store_true", help="probe the merged 20-class taxonomy")
    args = ap.parse_args()

    if args.merged:
        run(MANIFEST_DIR / "disease_merged_canonical.parquet", "disease20_merged_canonical")
    elif args.canonical:
        run(MANIFEST_DIR / "disease_raw27_canonical.parquet", "disease27_canonical")
        run(MANIFEST_DIR / "gate_canonical.parquet", "gate_canonical")
    else:
        run(MANIFEST_DIR / "disease_raw27.parquet", "disease27")
        run(MANIFEST_DIR / "gate.parquet", "gate")


if __name__ == "__main__":
    main()
