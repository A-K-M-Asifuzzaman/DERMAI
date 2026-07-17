"""Benchmark candidate backbones on this machine and pick the best that fits a budget.

FLOP counts do not predict MPS throughput well -- Apple's kernels are far more
efficient for some ops than others, and memory bandwidth often dominates. So measure
rather than extrapolate: a wrong guess here costs a whole night.

Prints a table and writes the recommendation to reports/backbone_choice.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import REPORT_DIR, get_device  # noqa: E402

# Ordered weakest -> strongest. Each entry: (timm name, input size, batch size).
# in22k pretraining transfers better to fine-grained texture than in1k, which is
# why the ConvNeXt entries use the 22k checkpoints.
CANDIDATES = [
    ("efficientnet_b0.ra_in1k", 224, 32),
    ("efficientnet_b0.ra_in1k", 288, 24),
    ("efficientnet_b3.ra2_in1k", 288, 24),
    ("convnext_tiny.fb_in22k_ft_in1k", 224, 32),
    ("convnext_tiny.fb_in22k_ft_in1k", 288, 24),
    ("convnext_small.fb_in22k_ft_in1k", 224, 24),
]

TRAIN_ROWS = 35_358  # classifier_canonical train split


def bench(name: str, size: int, bs: int, device, iters: int = 6) -> float | None:
    """Images/sec for a full training step (forward + backward + optimiser)."""
    try:
        model = timm.create_model(name, pretrained=False, num_classes=21).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(bs, 3, size, size, device=device)
        y = torch.randint(0, 21, (bs,), device=device)

        for _ in range(3):  # warmup: first steps include kernel compilation
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0

        del model, opt, x, y
        if device.type == "mps":
            torch.mps.empty_cache()
        return iters * bs / elapsed
    except Exception as exc:  # noqa: BLE001
        print(f"    {name}@{size}: {type(exc).__name__}: {str(exc)[:60]}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=10.0,
                    help="wall-clock budget for the whole run (default: one night)")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    device = get_device()
    print(f"device: {device} | budget: {args.budget_hours}h | epochs: {args.epochs}\n")
    print(f"{'backbone':<34}{'px':>5}{'bs':>4}{'img/s':>8}{'min/ep':>8}{'total':>8}  fits?")
    print("-" * 76)

    rows = []
    for name, size, bs in CANDIDATES:
        ips = bench(name, size, bs, device)
        if ips is None:
            continue
        min_ep = TRAIN_ROWS / ips / 60
        total_h = min_ep * args.epochs / 60
        fits = total_h <= args.budget_hours
        rows.append({"backbone": name, "size": size, "batch_size": bs,
                     "img_per_sec": round(ips, 1), "min_per_epoch": round(min_ep, 1),
                     "total_hours": round(total_h, 1), "fits": fits})
        short = name.split(".")[0]
        print(f"{short:<34}{size:>5}{bs:>4}{ips:>8.1f}{min_ep:>8.1f}{total_h:>7.1f}h  "
              f"{'yes' if fits else 'NO'}")

    fitting = [r for r in rows if r["fits"]]
    if not fitting:
        print("\nNothing fits the budget. Lower --epochs, or train on Colab (06b).")
        return

    # CANDIDATES is ordered weakest -> strongest, so the last fitting entry is the
    # most capable model that still finishes in time.
    best = fitting[-1]
    print(f"\nRECOMMENDED: {best['backbone']} @ {best['size']}px, batch {best['batch_size']}")
    print(f"  {best['min_per_epoch']} min/epoch x {args.epochs} epochs = {best['total_hours']}h")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "backbone_choice.json").write_text(
        json.dumps({"benchmarks": rows, "recommended": best, "epochs": args.epochs}, indent=2)
    )
    print(f"\n-> {REPORT_DIR / 'backbone_choice.json'}")


if __name__ == "__main__":
    main()
