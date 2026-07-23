"""MixUp and CutMix -- convex-combination augmentation in input and label space.

Both take two training examples and blend them. MixUp interpolates the whole image
(lam*A + (1-lam)*B); CutMix pastes a rectangular patch of B into A and sets lam to
the patch's area fraction. The target becomes the same convex combination of the
two labels, so the network is trained toward blended targets and can never drive a
single logit to +inf on one example -- which is precisely the overconfidence that
wrecks calibration on a small, noisy medical corpus. This is a regulariser that
improves *both* accuracy and the reliability curve, not a speed/accuracy trade.

They regularise differently, so alternating per batch is stronger than either
alone: MixUp smooths globally, while CutMix forces the model to identify the lesion
from a partial view instead of leaning on one dominant cue (a ruler, a corner
vignette). lam ~ Beta(alpha, alpha); alpha in ~0.2-1.0 keeps most draws near 0 or 1
(mild blends) with the occasional even mix.

We return `(y_a, y_b, lam)` and let the caller compute
`lam * loss(pred, y_a) + (1 - lam) * loss(pred, y_b)` rather than materialising a
soft target. For cross-entropy the two are algebraically identical, but the split
form composes with *any* hard-label criterion -- label smoothing, class weights,
focal loss -- without needing a bespoke soft-target loss.
"""

from __future__ import annotations

import numpy as np
import torch


def _rand_bbox(h: int, w: int, lam: float, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """A random box whose area is (1 - lam) of the image, clipped to the frame."""
    cut = float(np.sqrt(1.0 - lam))
    cw, ch = int(w * cut), int(h * cut)
    cx, cy = int(rng.integers(w)), int(rng.integers(h))
    x1, y1 = max(cx - cw // 2, 0), max(cy - ch // 2, 0)
    x2, y2 = min(cx + cw // 2, w), min(cy + ch // 2, h)
    return x1, y1, x2, y2


class MixupCutmix:
    """Per-batch MixUp *or* CutMix. Call on a `(images, labels)` batch."""

    def __init__(
        self,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        prob: float = 0.5,
        seed: int = 1337,
    ) -> None:
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.rng = np.random.default_rng(seed)

    @property
    def active(self) -> bool:
        return self.prob > 0 and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)

    def __call__(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        # Skip on this batch: return lam=1 so the caller's blended loss collapses to
        # the plain single-target loss with no special-casing.
        if not self.active or self.rng.random() > self.prob:
            return x, y, y, 1.0

        perm = torch.randperm(x.size(0), device=x.device)
        y_b = y[perm]
        use_cutmix = self.cutmix_alpha > 0 and (self.mixup_alpha <= 0 or self.rng.random() < 0.5)

        if use_cutmix:
            lam = float(self.rng.beta(self.cutmix_alpha, self.cutmix_alpha))
            x1, y1, x2, y2 = _rand_bbox(x.size(2), x.size(3), lam, self.rng)
            patch = x[perm, :, y1:y2, x1:x2].clone()  # clone: source and dest alias via perm
            x[:, :, y1:y2, x1:x2] = patch
            # Recompute lam from the *actual* clipped area, not the sampled value.
            lam = 1.0 - ((x2 - x1) * (y2 - y1) / (x.size(2) * x.size(3)))
        else:
            lam = float(self.rng.beta(self.mixup_alpha, self.mixup_alpha))
            x = lam * x + (1.0 - lam) * x[perm]

        return x, y, y_b, lam
