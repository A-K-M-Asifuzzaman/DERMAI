"""Datasets, transforms and loaders built from the manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(size: int = 224, strength: str = "derm") -> transforms.Compose:
    """Augmentation tuned for dermatology.

    Colour jitter is deliberately mild: hue and saturation carry real diagnostic
    signal in skin (erythema, pigmentation, the pink of an inflamed lesion), so
    the aggressive jitter typical of ImageNet recipes would destroy the feature
    we want the model to use. Geometry, by contrast, is free -- lesions have no
    canonical orientation, so flips and full rotation are safe.

    RandomResizedCrop is doing double duty here: it is the main augmentation and
    it is also what scrambles any residual resolution cue that survived
    canonicalisation, since each crop is resampled from a random scale.

    `strength`:
      "derm"   -- the mild, colour-preserving default above (recommended).
      "strong" -- adds TrivialAugmentWide on top. It is stronger regularisation
                  that pairs well with a bigger backbone and 20+ epochs on a GPU,
                  but it *does* include photometric ops (solarize, posterize) that
                  can distort the colour signal, so it is an opt-in ablation knob,
                  not the default. Photometric strength is capped by keeping the
                  mild ColorJitter as the final colour touch.
    """
    geo = [
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
    ]
    if strength == "strong":
        geo.append(transforms.TrivialAugmentWide())
    else:
        geo.append(transforms.RandomApply([transforms.RandomRotation(30)], p=0.5))
    return transforms.Compose(
        [
            *geo,
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
        ]
    )


def eval_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(size * 1.14)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, classes: list[str], transform) -> None:
        self.paths = frame["path"].tolist()
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.targets = np.array([self.class_to_idx[c] for c in frame["label"]], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.targets[i])


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list[str]
    class_weights: torch.Tensor


def _balanced_sampler(targets: np.ndarray, n_classes: int) -> WeightedRandomSampler:
    """Sample classes at equal rate.

    The corpus is imbalanced by ~5x after merging (Melanoma ~3.2k real vs Lupus
    ~345). Without this the model learns the prior and quietly starves the rare
    classes -- which include Lupus and Vasculitis, where a miss matters most.
    """
    counts = np.bincount(targets, minlength=n_classes).astype(np.float64)
    per_sample = (1.0 / np.maximum(counts, 1))[targets]
    return WeightedRandomSampler(
        weights=torch.as_tensor(per_sample, dtype=torch.double),
        num_samples=len(targets),
        replacement=True,
    )


def _subgroup_sampler(keys: np.ndarray) -> WeightedRandomSampler:
    """Sample each *subgroup* at equal rate, not each label.

    The gate needs this. Its positive class is `skin`, but that class is 28,848
    diseased close-ups and only 411 healthy ones -- healthy is 1.4% of the positives.
    Balancing on the label alone still shows the model a diseased lesion in ~99 of
    every 100 positive draws, so it learns "lesion photo = skin" and rejects healthy
    forearms. That is exactly the bug the first gate had.

    Balancing on (label, is_healthy) instead makes healthy skin a third of the diet,
    so `skin` comes to mean skin.
    """
    uniq, inv = np.unique(keys, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    per_sample = (1.0 / counts)[inv]
    return WeightedRandomSampler(
        weights=torch.as_tensor(per_sample, dtype=torch.double),
        num_samples=len(keys),
        replacement=True,
    )


def build_loaders(
    manifest: Path,
    size: int = 224,
    batch_size: int = 32,
    workers: int = 8,
    balanced: bool = True,
    balance_on: str | None = None,
    aug: str = "derm",
) -> Loaders:
    """`balance_on` names a column to balance instead of `label` (see _subgroup_sampler).

    `aug` selects the training augmentation strength (see `train_transform`).
    """
    df = pd.read_parquet(manifest)
    classes = sorted(df["label"].unique())

    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    train_ds = ManifestDataset(parts["train"], classes, train_transform(size, strength=aug))
    val_ds = ManifestDataset(parts["val"], classes, eval_transform(size))
    test_ds = ManifestDataset(parts["test"], classes, eval_transform(size))

    if not balanced:
        sampler = None
    elif balance_on:
        sampler = _subgroup_sampler(parts["train"][balance_on].to_numpy())
    else:
        sampler = _balanced_sampler(train_ds.targets, len(classes))
    common = dict(
        num_workers=workers,
        pin_memory=False,  # pin_memory is a CUDA concept; a no-op cost on MPS
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, **common)

    counts = np.bincount(train_ds.targets, minlength=len(classes))
    weights = torch.as_tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)

    return Loaders(train_loader, val_loader, test_loader, classes, weights)
