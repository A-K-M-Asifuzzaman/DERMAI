"""Measure the PIXEL-level provenance shortcut the metadata probe cannot see.

Why this exists
---------------
scripts/provenance_probe.py reads only width/height/bytes. After canonicalisation it
reported a +2.2pp residual and we concluded the shortcut was ~93% removed. That
conclusion was about *metadata* and said nothing about the pixels.

Visual inspection then showed the pixels carry a much cruder cue:

  * every DermNet-sourced image has "(c)Dermnet.com" burned into it
  * ISIC/HAM images are dermoscopic -- lesion fills the frame, uniform lighting, and
    some carry the dermatoscope's black circular vignette, rulers, surgical marker,
    or coloured stickers
  * DermNet images are clinical photographs -- body parts, backgrounds, ambient light

Our classes are *source-confounded*: Melanoma/BCC/Nevus/Benign Keratosis come from
ISIC/HAM, while Eczema/Tinea/Psoriasis/Lupus come from DermNet. So "predict the class"
partially reduces to "predict the source", which a model can do from a watermark
without learning any dermatology.

The probe
---------
Train a classifier on the pixels to predict SOURCE, not disease. Sources are inferred
from each class's dominant raw resolution (measured before canonicalisation). If source
is near-perfectly predictable, then every source-pure class inherits that accuracy for
free -- and the malignant classes are exactly the source-pure ones.

This is the honest counterpart to the metadata probe: same logic, one layer deeper.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR, REPORT_DIR, get_device  # noqa: E402
from dermai.data.datamodule import build_loaders  # noqa: E402
from dermai.train.loop import TrainConfig, build_model, evaluate, train  # noqa: E402

# Source attribution, from the dominant RAW resolution of each raw folder, measured
# over all real photos in scripts/build_manifest.py output (not a sample).
#   ISIC/HAM  -> dermoscopic (224x224 / 512x512 / 600x450 / 1024x1024)
#   DermNet   -> clinical photographs (720x472 / 720x480), watermarked
CLASS_SOURCE: dict[str, str] = {
    "Melanoma": "dermoscopic",            # 512x512 + 224x224 ISIC exports
    "Basal Cell Carcinoma": "dermoscopic",  # 1024x1024
    "Melanocytic Nevus": "mixed",         # HAM 600x450 + DermNet 720x472
    "Benign Keratosis": "dermoscopic",    # HAM BKL
    "Acne": "clinical",
    "Actinic Keratosis": "clinical",
    "Bullous Disease": "clinical",
    "Drug Eruption": "clinical",
    "Eczema": "clinical",
    "Fungal Infection": "clinical",
    "Infestations and Bites": "clinical",
    "Lichen Planus": "clinical",
    "Lupus": "clinical",
    "Psoriasis": "clinical",
    "Rosacea": "clinical",
    "Sun Damage": "clinical",
    "Vascular Tumor": "clinical",
    "Vasculitis": "clinical",
    "Vitiligo": "clinical",
    "Warts and Viral Infection": "clinical",
    "Healthy": "curated",                 # our own CLIP-filtered import
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2,
                    help="2 is plenty: if the task is trivial it will show immediately")
    ap.add_argument("--backbone", default="mobilenetv3_large_100.ra_in1k")
    args = ap.parse_args()

    src = MANIFEST_DIR / "classifier_canonical.parquet"
    df = pd.read_parquet(src)
    df["label"] = df["label"].map(CLASS_SOURCE)
    if df["label"].isna().any():
        raise SystemExit(f"unmapped classes: {df[df.label.isna()].label.unique()}")

    # Drop 'mixed' and 'curated': the question is whether the two dominant source
    # families are separable, and a class spanning both would blur the answer.
    df = df[df["label"].isin(["dermoscopic", "clinical"])].reset_index(drop=True)

    tmp = MANIFEST_DIR / "_source_probe.parquet"
    df.to_parquet(tmp, index=False)

    print("PIXEL-LEVEL SOURCE PROBE")
    print("predicting the SOURCE DATASET from the image, not the disease\n")
    print(df.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())

    loaders = build_loaders(tmp, size=224, batch_size=64, workers=6, balanced=True)
    device = get_device()
    cfg = TrainConfig(backbone=args.backbone, size=224, batch_size=64, epochs=args.epochs,
                      workers=6, lr_head=1e-3, lr_backbone=2e-4)
    model = build_model(cfg.backbone, len(loaders.classes), device)
    result = train(model, loaders, cfg, REPORT_DIR / "_source_probe_ckpt", tag="source_probe")

    ckpt = torch.load(result["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, loaders.test, device)

    majority = df[df.split == "test"].label.value_counts(normalize=True).iloc[0]
    print(f"\n{'=' * 66}")
    print(f"  majority floor        {majority:6.1%}")
    print(f"  source balanced-acc   {test['balanced_acc']:6.1%}   <-- from pixels")
    print(f"  source accuracy       {test['acc']:6.1%}")
    print(f"{'=' * 66}")

    if test["balanced_acc"] > 0.90:
        print("\n  The source dataset is trivially recoverable from the pixels.")
        print("  Every source-pure class therefore inherits that separability for free,")
        print("  WITHOUT the model learning any dermatology. The malignant classes")
        print("  (Melanoma, BCC) are source-pure, which is why their recall is highest.")
        print("\n  This is a confound, not a result. It must be stated in the write-up.")

    pd.DataFrame([{
        "source_balanced_acc": test["balanced_acc"],
        "source_acc": test["acc"],
        "majority_floor": float(majority),
        "backbone": args.backbone,
        "epochs": args.epochs,
    }]).to_csv(REPORT_DIR / "source_probe.csv", index=False)
    tmp.unlink(missing_ok=True)
    print(f"\n-> {REPORT_DIR / 'source_probe.csv'}")


if __name__ == "__main__":
    main()
