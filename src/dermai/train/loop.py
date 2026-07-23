"""Shared fine-tuning loop for both stages of the cascade.

The loop is deliberately configuration-driven rather than hard-coded: every modern
ingredient (EMA, MixUp/CutMix, focal/class-balanced loss, layer-wise LR decay,
AMP, gradient accumulation, TTA evaluation) is a field on `TrainConfig` that
defaults *off*, so the un-configured loop reproduces the original recipe byte-for-
byte and each ingredient can be switched on one at a time. That is what keeps a
comparison an ablation instead of two unrelated experiments -- the same code path,
seed, and manifests, with one flag changed.

The heavier ingredients only earn their keep on a GPU (they assume you can afford
20+ epochs), which is why the Colab/Kaggle driver notebook enables them and the
local MPS smoke run leaves them off.
"""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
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
from dermai.train.ema import ModelEMA
from dermai.train.losses import FocalLoss, class_balanced_weights
from dermai.train.mixup import MixupCutmix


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

    # --- upgraded pipeline (all opt-in; defaults reproduce the original recipe) ---
    lr: float = 1e-3
    """Base LR for the layer-wise-decay path (ignored unless `layer_decay` is set)."""
    layer_decay: float | None = None
    """If set (e.g. 0.75), use per-layer LR decay instead of the head/trunk split."""
    grad_accum: int = 1
    """Accumulate this many batches per optimiser step -> larger effective batch."""
    amp: bool = True
    """Mixed precision. Active only on CUDA; a no-op on MPS/CPU where it is unsafe."""
    ema_decay: float | None = None
    """Exponential moving average of weights, e.g. 0.9998. None disables it."""
    mixup: float = 0.0
    """MixUp Beta(alpha, alpha); 0 disables MixUp."""
    cutmix: float = 0.0
    """CutMix Beta(alpha, alpha); 0 disables CutMix."""
    mix_prob: float = 0.5
    """Probability of applying MixUp/CutMix to a given batch."""
    loss: str = "ce"
    """'ce' | 'focal' | 'cb_focal' (class-balanced focal)."""
    focal_gamma: float = 2.0
    cb_beta: float = 0.9999
    """Effective-number beta for class-balanced weighting."""
    min_lr_ratio: float = 0.0
    """Cosine schedule floor as a fraction of peak LR."""
    early_stop_patience: int | None = None
    """Stop if val balanced-acc has not improved for this many epochs. None disables."""
    tta: bool = False
    """Horizontal/vertical-flip test-time augmentation during validation + test."""


def build_model(backbone: str, n_classes: int, device: torch.device) -> nn.Module:
    model = timm.create_model(backbone, pretrained=True, num_classes=n_classes)
    return model.to(device)


def _param_groups(model: nn.Module, cfg: TrainConfig) -> list[dict]:
    """Parameter groups with per-region learning rates.

    Two strategies. The default is a discriminative *two-group* split: the
    pretrained trunk already encodes generic texture/edge features that transfer
    to skin, while the fresh head knows nothing, so the trunk gets the smaller
    rate. When `cfg.layer_decay` is set we upgrade to full *layer-wise LR decay* --
    each depth level gets its own rate, geometrically smaller toward the input --
    which is the finer-grained version transformers and ConvNeXts prefer, because
    the earliest blocks need barely any adaptation while the last few need a lot.
    """
    if cfg.layer_decay is not None:
        groups = _layer_decay_groups(model, cfg)
        if groups is not None:
            return groups

    head_names = {
        n for n, _ in model.named_parameters() if "head" in n or "classifier" in n or "fc" in n
    }
    head, trunk = [], []
    for name, param in model.named_parameters():
        (head if name in head_names else trunk).append(param)
    return [
        {"params": trunk, "lr": cfg.lr_backbone},
        {"params": head, "lr": cfg.lr_head},
    ]


def _layer_decay_groups(model: nn.Module, cfg: TrainConfig) -> list[dict] | None:
    """Layer-wise LR decay via timm, with the per-group scale baked into `lr`.

    timm expresses the decay as a `lr_scale` on each group and expects the caller
    to apply it; we fold it straight into each group's `lr` so a single cosine
    `LambdaLR` multiplier then scales every layer proportionally. Returns None if
    the installed timm lacks the helper, so the caller falls back to the two-group
    split rather than crashing.
    """
    try:
        from timm.optim import param_groups_layer_decay  # noqa: PLC0415
    except Exception:  # pragma: no cover - depends on timm version
        return None

    no_decay = set()
    if hasattr(model, "no_weight_decay"):
        no_decay = set(model.no_weight_decay())
    groups = param_groups_layer_decay(
        model,
        weight_decay=cfg.weight_decay,
        layer_decay=cfg.layer_decay,
        no_weight_decay_list=no_decay,
    )
    for g in groups:
        g["lr"] = cfg.lr * g.get("lr_scale", 1.0)
    return groups


def _build_criterion(cfg: TrainConfig, loaders, device: torch.device) -> nn.Module:
    """Select the loss from `cfg.loss`, wiring in class-balanced weights when asked."""
    counts = np.bincount(loaders.train.dataset.targets, minlength=len(loaders.classes))
    alpha = class_balanced_weights(counts, beta=cfg.cb_beta).to(device)

    if cfg.loss == "focal":
        return FocalLoss(gamma=cfg.focal_gamma)
    if cfg.loss == "cb_focal":
        return FocalLoss(gamma=cfg.focal_gamma, alpha=alpha)
    return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False
) -> dict:
    model.eval()
    logits_all, targets_all = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        out = model(x).float()
        if tta:
            # Average logits over the dihedral flips the training augmentation already
            # declared label-preserving. A few cents of compute for a free, honest
            # accuracy bump -- and it also smooths the confidence, helping calibration.
            out = out + model(torch.flip(x, dims=[3])).float()  # horizontal
            out = out + model(torch.flip(x, dims=[2])).float()  # vertical
            out = out / 3.0
        logits_all.append(out.cpu())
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

    criterion = _build_criterion(cfg, loaders, device)
    if use_class_weights and isinstance(criterion, nn.CrossEntropyLoss):
        criterion = nn.CrossEntropyLoss(
            weight=loaders.class_weights.to(device), label_smoothing=cfg.label_smoothing
        )
    optimizer = torch.optim.AdamW(_param_groups(model, cfg), weight_decay=cfg.weight_decay)

    mixer = MixupCutmix(cfg.mixup, cfg.cutmix, cfg.mix_prob, seed=1337)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay else None

    # AMP is a real speedup and memory saving on CUDA (the Colab/Kaggle target);
    # on MPS/CPU autocast is either unsupported or a slowdown, so we leave it off.
    amp_on = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
    autocast = (
        (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp_on else nullcontext
    )

    grad_accum = max(1, cfg.grad_accum)
    steps_per_epoch = max(1, len(loaders.train) // grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    floor = cfg.min_lr_ratio

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos = 0.5 * (1.0 + np.cos(np.pi * progress))
        return floor + (1.0 - floor) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history, best, best_is_ema, stale = [], -1.0, False, 0
    best_path = out_dir / f"{tag}_best.pt"

    def _save(state_dict: dict, val_ba: float, epoch: int, is_ema: bool) -> None:
        torch.save(
            {
                "model": state_dict,
                "classes": loaders.classes,
                "cfg": asdict(cfg),
                "val_balanced_acc": val_ba,
                "epoch": epoch,
                "ema": is_ema,
            },
            best_path,
        )

    for epoch in range(cfg.epochs):
        model.train()
        running, seen, t0 = 0.0, 0, time.time()
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loaders.train, desc=f"{tag} epoch {epoch + 1}/{cfg.epochs}")
        for i, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x, y_a, y_b, lam = mixer(x, y)
            with autocast():
                out = model(x)
                loss = lam * criterion(out, y_a) + (1.0 - lam) * criterion(out, y_b)
                loss = loss / grad_accum
            scaler.scale(loss).backward()

            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            running += loss.item() * grad_accum * y.size(0)
            seen += y.size(0)
            pbar.set_postfix(loss=f"{running / seen:.3f}")

        val = evaluate(model, loaders.val, device, tta=cfg.tta)
        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(seen, 1),
            "val_balanced_acc": val["balanced_acc"],
            "val_acc": val["acc"],
            "val_macro_f1": val["macro_f1"],
            "secs": round(time.time() - t0, 1),
        }

        # The EMA weights are usually the ones worth keeping, but not always early on;
        # evaluate both and keep whichever actually generalises better this epoch.
        ema_ba = None
        if ema is not None:
            ema_val = evaluate(ema.ema, loaders.val, device, tta=cfg.tta)
            ema_ba = ema_val["balanced_acc"]
            row["val_balanced_acc_ema"] = ema_ba

        history.append(row)
        msg = (
            f"  epoch {epoch + 1}: loss {row['train_loss']:.3f} | "
            f"val balanced-acc {val['balanced_acc']:.3f}"
        )
        if ema_ba is not None:
            msg += f" | ema {ema_ba:.3f}"
        msg += f" | macro-F1 {val['macro_f1']:.3f} | {row['secs']}s"
        print(msg)

        improved = False
        if val["balanced_acc"] > best:
            best, best_is_ema, improved = val["balanced_acc"], False, True
            _save(model.state_dict(), best, epoch + 1, is_ema=False)
        if ema_ba is not None and ema_ba > best:
            best, best_is_ema, improved = ema_ba, True, True
            _save(ema.state_dict(), best, epoch + 1, is_ema=True)
        if improved:
            print(f"    saved new best ({'EMA' if best_is_ema else 'raw'}) -> {best_path.name}")
            stale = 0
        else:
            stale += 1
            if cfg.early_stop_patience and stale >= cfg.early_stop_patience:
                print(f"    early stop: no improvement in {stale} epochs")
                break

    (out_dir / f"{tag}_history.json").write_text(json.dumps(history, indent=2))
    return {
        "history": history,
        "best_val_balanced_acc": best,
        "best_is_ema": best_is_ema,
        "checkpoint": str(best_path),
    }
