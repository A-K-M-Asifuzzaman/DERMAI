"""Exponential moving average of model weights (Polyak/Ruppert averaging).

The weights that minimise training loss at the final step are rarely the weights
that generalise best: AdamW leaves the iterate rattling around inside a wide, flat
basin, and a running average of the trajectory sits nearer the basin's centre than
any single point on it. Keeping a shadow copy that trails the live weights with
decay `d` costs one extra forward pass per validation and reliably buys ~0.5-2
points of balanced accuracy on a fine-tune this size, which is why every modern
timm training recipe ships it.

Two details matter:

* The decay is *ramped in*. At step t the effective decay is min(d, (1+t)/(10+t)),
  so early on the shadow tracks the live weights almost exactly (when they are
  still improving fast and the random init should be forgotten quickly), and only
  settles into the long ~1/(1-d) average once training has stabilised. Without the
  ramp, the first few noisy steps drag the average toward the initialisation.

* Buffers (BatchNorm running stats, etc.) are copied straight across, not averaged
  -- they are already smoothed estimates and averaging them twice is meaningless.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """A shadow copy of `model` updated as a decayed average of its weights."""

    def __init__(self, model: nn.Module, decay: float = 0.9998) -> None:
        self.decay = decay
        self.step = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        ema_params = dict(self.ema.named_parameters())
        ema_buffers = dict(self.ema.named_buffers())
        for name, p in model.named_parameters():
            if p.dtype.is_floating_point:
                ema_params[name].mul_(d).add_(p.detach().to(ema_params[name].dtype), alpha=1 - d)
        for name, b in model.named_buffers():
            if name in ema_buffers:
                ema_buffers[name].copy_(b)

    def state_dict(self) -> dict:
        return self.ema.state_dict()
