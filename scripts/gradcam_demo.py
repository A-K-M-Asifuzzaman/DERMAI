"""Grad-CAM contact sheets: is the model looking at the lesion?

After spending this project removing shortcuts the dataset offered, the obvious
question is whether the trained model found another one. A saliency map that lands
on a ruler, a hair, a vignette or the photographer's finger is evidence it did.

Produces one sheet per class: original above, class-specific saliency below, for
correctly-classified test images. Also produces a sheet of *misclassified* images,
which is the more informative half -- a confident error whose attention sits off-lesion
tells you what the model actually keyed on.

Read with care: Grad-CAM shows *where*, never *why*. Correct placement is weak
evidence; misplacement is strong evidence of a problem. It falsifies, not confirms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import CHECKPOINT_DIR, MANIFEST_DIR, REPORT_DIR, get_device  # noqa: E402
from dermai.data.datamodule import eval_transform  # noqa: E402
from dermai.eval.gradcam import explain  # noqa: E402
from dermai.train.loop import build_model  # noqa: E402

CELL = 190


def sheet(pairs: list[tuple[Image.Image, Image.Image, str]], out: Path) -> None:
    """Two rows per group: originals on top, saliency beneath, captioned."""
    n = len(pairs)
    if n == 0:
        return
    grid = Image.new("RGB", (CELL * n, CELL * 2 + 26), (252, 252, 251))
    draw = ImageDraw.Draw(grid)
    for i, (orig, cam, caption) in enumerate(pairs):
        grid.paste(orig.resize((CELL, CELL)), (i * CELL, 0))
        grid.paste(cam.resize((CELL, CELL)), (i * CELL, CELL))
        draw.text((i * CELL + 4, CELL * 2 + 6), caption[: 30], fill=(11, 11, 11))
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, quality=90)


@torch.no_grad()
def _predict(model, paths: list[str], size: int, device) -> np.ndarray:
    out = []
    tf = eval_transform(size)
    for p in paths:
        with Image.open(p) as im:
            x = tf(im.convert("RGB")).unsqueeze(0).to(device)
        out.append(torch.softmax(model(x).float(), 1)[0].cpu().numpy())
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="classifier")
    ap.add_argument("--manifest", default="classifier_canonical.parquet")
    ap.add_argument("--per-sheet", type=int, default=8)
    args = ap.parse_args()

    device = get_device()
    ckpt = torch.load(CHECKPOINT_DIR / f"{args.tag}_best.pt", map_location=device,
                      weights_only=False)
    classes = ckpt["classes"]
    size = int(ckpt["cfg"]["size"])
    model = build_model(ckpt["cfg"]["backbone"], len(classes), device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    df = pd.read_parquet(MANIFEST_DIR / args.manifest)
    test = df[df["split"] == "test"].reset_index(drop=True)

    # Sample rather than score all 4k test images: this is a qualitative check.
    #
    # Built with an explicit concat rather than groupby().apply(): in pandas 2.x the
    # grouping column is excluded from the result, which silently dropped 'label' and
    # blew up 40 lines later with a bare KeyError.
    parts = [
        group.sample(min(len(group), 12), random_state=1337)
        for _, group in test.groupby("label")
    ]
    sample = pd.concat(parts, ignore_index=True)

    probs = _predict(model, sample["path"].tolist(), size, device)
    preds = probs.argmax(1)
    pred_labels = [classes[i] for i in preds]
    conf = probs.max(1)
    sample["pred"] = pred_labels
    sample["conf"] = conf
    sample["correct"] = sample["pred"] == sample["label"]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cam_dir = REPORT_DIR / "gradcam"
    cam_dir.mkdir(exist_ok=True)

    # --- correct, high-confidence: attention should sit on the lesion ---
    hits = sample[sample["correct"]].sort_values("conf", ascending=False)
    for label, group in hits.groupby("label"):
        rows = group.head(args.per_sheet)
        pairs = []
        for _, r in rows.iterrows():
            with Image.open(r["path"]) as im:
                img = im.convert("RGB")
            cam, _ = explain(model, img, size, device, class_idx=classes.index(label))
            pairs.append((img, cam, f"{r['conf']:.2f}"))
        sheet(pairs, cam_dir / f"correct_{label.replace('/', '_')}.jpg")
    print(f"  wrote {hits['label'].nunique()} correct-prediction sheets")

    # --- confident errors: the informative half ---
    misses = sample[~sample["correct"]].sort_values("conf", ascending=False).head(args.per_sheet)
    pairs = []
    for _, r in misses.iterrows():
        with Image.open(r["path"]) as im:
            img = im.convert("RGB")
        # Explain the *predicted* class: we want to see what drove the wrong answer.
        cam, _ = explain(model, img, size, device, class_idx=classes.index(r["pred"]))
        pairs.append((img, cam, f"{r['pred'][:14]} {r['conf']:.2f}"))
    sheet(pairs, cam_dir / "confident_errors.jpg")
    print(f"  wrote confident_errors.jpg ({len(misses)} images)")

    print(f"\nsampled {len(sample)} test images | accuracy on sample: {sample['correct'].mean():.1%}")
    print(f"sheets -> {cam_dir}")


if __name__ == "__main__":
    main()
