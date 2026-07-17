"""Grad-CAM: check the model is looking at the lesion, not the background.

This is not decoration. Given how much of this project has been spent removing
shortcuts the dataset offered, the obvious question is whether the trained model
found another one -- a ruler, a hair, a vignette, the photographer's finger. A
saliency map that consistently lands off-lesion is evidence it did.

Grad-CAM (Selvaraju et al. 2017) weights the final conv feature maps by the
gradient of the target logit with respect to them, so the result is class-specific:
you can ask "what made you say Melanoma", not merely "what is salient".

Read with care. Grad-CAM shows *where*, never *why*, and a well-placed heatmap is
weak evidence of correct reasoning -- the model can attend to the lesion and still
key off its colour cast. It falsifies, it does not confirm.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dermai.data.datamodule import IMAGENET_MEAN, IMAGENET_STD, eval_transform


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model.eval()
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        # Keep the handles so callers can detach the hooks; leaving them attached
        # makes every later forward pass allocate feature maps it never uses.
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, out) -> None:
        self.activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        # No torch.no_grad here: Grad-CAM needs the backward pass.
        logits = self.model(x)
        idx = int(logits.argmax(1).item()) if class_idx is None else class_idx

        self.model.zero_grad(set_to_none=True)
        logits[0, idx].backward()

        # Channel weights = global-average-pooled gradients.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()

        # Normalise per-image: Grad-CAM magnitudes are not comparable across images,
        # so an absolute scale would be misleading.
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, idx


def find_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """Last conv layer -- the deepest place that still has spatial structure."""
    conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv = module
    if conv is None:
        raise ValueError("no Conv2d found; Grad-CAM needs a convolutional trunk")
    return conv


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend the CAM over the image using the project's sequential blue ramp."""
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    from dermai.eval.plots import BLUE_RAMP  # noqa: PLC0415

    cmap = LinearSegmentedColormap.from_list("cam", BLUE_RAMP)
    base = image.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    heat = (cmap(cam)[..., :3] * 255).astype(np.uint8)
    blended = (np.asarray(base) * (1 - alpha) + heat * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def explain(model: torch.nn.Module, image: Image.Image, size: int, device: torch.device,
            class_idx: int | None = None) -> tuple[Image.Image, int]:
    x = eval_transform(size)(image.convert("RGB")).unsqueeze(0).to(device)
    cam_obj = GradCAM(model, find_target_layer(model))
    try:
        cam, idx = cam_obj(x, class_idx)
    finally:
        cam_obj.remove()

    # Rebuild the *transformed* view so the heatmap lines up with what the model saw
    # (centre-cropped), not with the original framing.
    denorm = x[0].cpu().numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    seen = Image.fromarray((np.clip(denorm, 0, 1) * 255).astype(np.uint8))
    return overlay(seen, cam), idx
