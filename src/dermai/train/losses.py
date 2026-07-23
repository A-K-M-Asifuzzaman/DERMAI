"""Losses for long-tailed, noisy classification, beyond plain cross-entropy.

The corpus is imbalanced ~5x after merging and several classes are genuinely hard
(Lupus, Vasculitis) with few real photos. Two tools help where a weighted softmax
alone does not:

* Focal loss down-weights easy, already-correct examples, redirecting gradient to
  the hard and rare ones.
* Class-balanced re-weighting by the *effective number* of samples corrects the
  imbalance without the over-correction that raw inverse-frequency inflicts on the
  head classes.

Both are opt-in from `TrainConfig`; the default remains label-smoothed CE.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multiclass focal loss (Lin et al. 2017).

    Scales each example's cross-entropy by (1 - p_t)^gamma, where p_t is the
    predicted probability of the true class. Easy examples (p_t -> 1) contribute
    almost nothing, so the optimiser stops polishing the head classes it already
    gets and spends its capacity on the hard tail. `alpha` is an optional per-class
    weight (e.g. class-balanced weights) applied on top.
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        focal = (1.0 - logp_t.exp()).pow(self.gamma)
        loss = -focal * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha.to(loss.device)[target]
        return loss.mean()


def class_balanced_weights(counts: np.ndarray, beta: float = 0.9999) -> torch.Tensor:
    """Effective-number-of-samples weights (Cui et al. 2019), normalised to mean 1.

    Inverse-frequency weighting (1/n) over-corrects: the 3,000th near-duplicate
    melanoma adds almost no new information, so punishing the head by its full count
    starves it. The effective number (1 - beta^n)/(1 - beta) saturates -- it treats
    those 3,000 as perhaps ~800 *effective* samples -- giving a gentler, better-
    calibrated re-weighting. beta -> 1 approaches inverse frequency; beta = 0
    approaches uniform.
    """
    counts = np.asarray(counts, dtype=np.float64)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-8)
    w = w / w.sum() * len(counts)
    return torch.as_tensor(w, dtype=torch.float32)
