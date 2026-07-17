"""Stage 1: skin vs non-skin out-of-distribution gate.

This model exists to reject the photo of a keyboard, a cat, or a chest X-ray before
it reaches the disease classifier -- which, being a softmax over skin conditions,
will otherwise confidently label a cat as eczema.

Deliberately small. The metadata probe reached 99% on the raw files, so on the
raw data this task was trivial for the wrong reason; on canonical images the cue
is gone, but distinguishing skin from a cat is still an easy visual problem and
does not warrant a large backbone. Spending capacity here buys nothing and costs
latency on every single request.

v2: trained on gate_v2_canonical, which adds the curated Healthy images to the
positive class, sampled by `subgroup` so healthy skin gets equal exposure to
diseased skin. v1 was trained on a positive class containing only pathology and
consequently scored genuine healthy forearms at p_skin = 0.136 -- it had learned
"lesion photo", not "skin", and would have rejected healthy users at the door.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import CHECKPOINT_DIR, MANIFEST_DIR, get_device  # noqa: E402
from dermai.data.datamodule import build_loaders  # noqa: E402
from dermai.train.loop import TrainConfig, build_model, evaluate, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_large_100.ra_in1k")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--manifest", default="gate_v2_canonical.parquet")
    ap.add_argument("--balance-on", default="subgroup", help="column to balance sampling on")
    ap.add_argument("--tag", default="gate_v2")
    args = ap.parse_args()

    cfg = TrainConfig(
        backbone=args.backbone,
        size=args.size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        workers=args.workers,
        lr_head=1e-3,
        lr_backbone=2e-4,
    )

    loaders = build_loaders(
        MANIFEST_DIR / args.manifest,
        size=cfg.size,
        batch_size=cfg.batch_size,
        workers=cfg.workers,
        balanced=True,
        balance_on=args.balance_on,
    )
    print(f"gate classes: {loaders.classes} | balancing on: {args.balance_on or 'label'}")
    print(f"train {len(loaders.train.dataset)} | val {len(loaders.val.dataset)} | test {len(loaders.test.dataset)}")

    device = get_device()
    print(f"device: {device} | backbone: {cfg.backbone}")
    model = build_model(cfg.backbone, len(loaders.classes), device)

    result = train(model, loaders, cfg, CHECKPOINT_DIR, tag=args.tag)
    print(f"\nbest val balanced-acc: {result['best_val_balanced_acc']:.4f}")

    import torch

    ckpt = torch.load(result["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, loaders.test, device)
    print(f"TEST balanced-acc {test['balanced_acc']:.4f} | acc {test['acc']:.4f} | macro-F1 {test['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
