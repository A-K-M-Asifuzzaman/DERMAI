"""Stage 2: fine-grained skin condition classifier over the merged taxonomy.

Backbone choice is hardware-driven and worth stating honestly. Measured on this M3
Pro via MPS, MobileNetV3-Large sustains ~131 img/s. EfficientNet-B0 (0.39 GFLOPs)
lands near ~50 img/s, so 12 epochs over the 34k training rows costs ~2.5 hours --
tolerable. ConvNeXt-Tiny (4.5 GFLOPs) would be ~16 hours locally, which is not.

So: EfficientNet-B0 is the default for the local run, and notebooks/train_colab.ipynb
runs the same `train()` with a heavier backbone on a T4/A100. Same code path, same
manifests, same seed -- only --backbone changes, which is what makes the comparison
an ablation rather than two unrelated experiments.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import CHECKPOINT_DIR, MANIFEST_DIR, REPORT_DIR, get_device  # noqa: E402
from dermai.data.datamodule import build_loaders  # noqa: E402
from dermai.train.loop import TrainConfig, build_model, evaluate, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b0.ra_in1k")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--manifest",
        default="classifier_canonical.parquet",
        help="use disease_raw27_canonical.parquet to reproduce the un-merged baseline",
    )
    ap.add_argument("--tag", default="classifier")
    args = ap.parse_args()

    cfg = TrainConfig(
        backbone=args.backbone,
        size=args.size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        workers=args.workers,
    )

    loaders = build_loaders(
        MANIFEST_DIR / args.manifest,
        size=cfg.size,
        batch_size=cfg.batch_size,
        workers=cfg.workers,
        balanced=True,
    )
    print(f"{len(loaders.classes)} classes: {loaders.classes}")
    print(f"train {len(loaders.train.dataset)} | val {len(loaders.val.dataset)} | test {len(loaders.test.dataset)}")

    device = get_device()
    print(f"device: {device} | backbone: {cfg.backbone}")
    model = build_model(cfg.backbone, len(loaders.classes), device)

    result = train(model, loaders, cfg, CHECKPOINT_DIR, tag=args.tag)
    print(f"\nbest val balanced-acc: {result['best_val_balanced_acc']:.4f}")

    ckpt = torch.load(result["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, loaders.test, device)

    print(
        f"TEST balanced-acc {test['balanced_acc']:.4f} | acc {test['acc']:.4f} "
        f"| macro-F1 {test['macro_f1']:.4f}"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        REPORT_DIR / f"{args.tag}_test_logits.npz",
        logits=test["logits"].numpy(),
        targets=test["targets"],
        classes=np.array(loaders.classes),
    )
    (REPORT_DIR / f"{args.tag}_test_metrics.json").write_text(
        json.dumps(
            {
                "balanced_acc": test["balanced_acc"],
                "acc": test["acc"],
                "macro_f1": test["macro_f1"],
                "classes": loaders.classes,
                "backbone": cfg.backbone,
                "manifest": args.manifest,
            },
            indent=2,
        )
    )
    print(f"artefacts -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
