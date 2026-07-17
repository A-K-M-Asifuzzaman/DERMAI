"""Shared fine-tuning loop for both stages of the cascade."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dermai.config import get_device


@dataclass
class TrainConfig:
    backbone: str = "convnext_tiny.fb_in22k_ft_in1k"
    size: int = 224
    batch_size: int = 32
    epochs: int = 12
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 1
    workers: int = 8


def build_model(backbone: str, n_classes: int, device: torch.device) -> nn.Module:
    model = timm.create_model(backbone, pretrained=True, num_classes=n_classes)
    return model.to(device)


def _param_groups(model: nn.Module, cfg: TrainConfig) -> list[dict]:
    """Discriminative learning rates.

    The pretrained trunk already encodes generic texture/edge features that transfer
    to skin; the fresh head knows nothing. Driving both at the same rate either
    wrecks the trunk or starves the head, so the trunk gets 10x the smaller rate.
    """
    head_names = {n for n, _ in model.named_parameters() if "head" in n or "classifier" in n or "fc" in n}
    head, trunk = [], []
    for name, param in model.named_parameters():
        (head if name in head_names else trunk).append(param)
    return [
        {"params": trunk, "lr": cfg.lr_backbone},
        {"params": head, "lr": cfg.lr_head},
    ]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits_all, targets_all = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        out = model(x.to(device, non_blocking=True))
        logits_all.append(out.float().cpu())
        targets_all.append(y)
    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all).numpy()
    preds = logits.argmax(1).numpy()
    return {
        # Balanced accuracy is the headline, not plain accuracy: with a ~5x class
        # imbalance, plain accuracy rewards a model that ignores the rare classes.
        "balanced_acc": float(balanced_accuracy_score(targets, preds)),
        "acc": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "logits": logits,
        "targets": targets,
    }


def train(
    model: nn.Module,
    loaders,
    cfg: TrainConfig,
    out_dir: Path,
    tag: str,
    use_class_weights: bool = False,
) -> dict:
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    weight = loaders.class_weights.to(device) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(_param_groups(model, cfg), weight_decay=cfg.weight_decay)

    steps_per_epoch = len(loaders.train)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history, best = [], -1.0
    best_path = out_dir / f"{tag}_best.pt"

    for epoch in range(cfg.epochs):
        model.train()
        running, seen, t0 = 0.0, 0, time.time()
        pbar = tqdm(loaders.train, desc=f"{tag} epoch {epoch + 1}/{cfg.epochs}")
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)
            pbar.set_postfix(loss=f"{running / seen:.3f}")

        val = evaluate(model, loaders.val, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(seen, 1),
            "val_balanced_acc": val["balanced_acc"],
            "val_acc": val["acc"],
            "val_macro_f1": val["macro_f1"],
            "secs": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"  epoch {epoch + 1}: loss {row['train_loss']:.3f} | "
            f"val balanced-acc {val['balanced_acc']:.3f} | macro-F1 {val['macro_f1']:.3f} "
            f"| {row['secs']}s"
        )

        if val["balanced_acc"] > best:
            best = val["balanced_acc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": loaders.classes,
                    "cfg": asdict(cfg),
                    "val_balanced_acc": best,
                    "epoch": epoch + 1,
                },
                best_path,
            )
            print(f"    saved new best -> {best_path.name}")

    (out_dir / f"{tag}_history.json").write_text(json.dumps(history, indent=2))
    return {"history": history, "best_val_balanced_acc": best, "checkpoint": str(best_path)}
