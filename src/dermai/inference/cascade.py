"""The two-stage inference cascade.

    image -> [gate: is this skin?] -> [classifier: which condition?] -> result

Design decisions worth defending
--------------------------------
Two stages, not the three originally sketched. "Healthy" is a class inside the
classifier rather than a separate diseased/healthy binary, because a third stage
multiplies error rates (0.95 * 0.95 * 0.85 ~ 0.77 end-to-end) and a stage-2 mistake
is unrecoverable -- once a healthy photo is routed to "diseased", nothing downstream
can undo it. A 21st softmax class costs nothing and lets healthy compete against
every condition simultaneously.

The gate is a genuine OOD reject, not decoration. Stage 2 is a softmax over skin
conditions: hand it a photo of a cat and it will return a confident dermatological
answer, because softmax cannot express "none of the above". The gate is what makes
abstention possible.

Both stages are temperature-scaled. Confidence is shown to users and drives the
urgency banner, so it has to mean something.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dermai.config import CHECKPOINT_DIR, get_device
from dermai.data.datamodule import eval_transform
from dermai.data.taxonomy import URGENCY
from dermai.train.loop import build_model


@dataclass
class Prediction:
    label: str
    probability: float


@dataclass
class CascadeResult:
    is_skin: bool
    p_skin: float
    predictions: list[Prediction] = field(default_factory=list)
    urgency: str | None = None
    abstained: bool = False
    reason: str | None = None

    @property
    def top(self) -> Prediction | None:
        return self.predictions[0] if self.predictions else None


class Cascade:
    def __init__(
        self,
        gate_ckpt: Path | None = None,
        clf_ckpt: Path | None = None,
        gate_threshold: float = 0.5,
        abstain_threshold: float = 0.30,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or get_device()
        self.gate_threshold = gate_threshold
        # Below this top-1 probability we decline to name a condition. The corpus is
        # noisy and several classes are genuinely hard; a confident wrong label is
        # worse than "I am not sure" when the subject is possibly cancer.
        self.abstain_threshold = abstain_threshold

        self.gate, self.gate_classes, self.gate_t, self.gate_size = self._load(
            gate_ckpt or CHECKPOINT_DIR / "gate_v2_best.pt"
        )
        self.clf, self.clf_classes, self.clf_t, self.clf_size = self._load(
            clf_ckpt or CHECKPOINT_DIR / "classifier_best.pt"
        )
        self.skin_idx = self.gate_classes.index("skin")

    def _load(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"checkpoint missing: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        classes = ckpt["classes"]
        model = build_model(ckpt["cfg"]["backbone"], len(classes), self.device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        # Temperature is fitted post-hoc on val; absent means uncalibrated (T=1).
        return model, classes, float(ckpt.get("temperature", 1.0)), int(ckpt["cfg"]["size"])

    @torch.no_grad()
    def _probs(self, model, image: Image.Image, size: int, temperature: float) -> np.ndarray:
        x = eval_transform(size)(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = model(x).float() / temperature
        return torch.softmax(logits, dim=1)[0].cpu().numpy()

    def predict(self, image: Image.Image, top_k: int = 3) -> CascadeResult:
        gate_p = self._probs(self.gate, image, self.gate_size, self.gate_t)
        p_skin = float(gate_p[self.skin_idx])

        if p_skin < self.gate_threshold:
            return CascadeResult(
                is_skin=False,
                p_skin=p_skin,
                abstained=True,
                reason="This does not look like a photo of skin, so no assessment was made.",
            )

        probs = self._probs(self.clf, image, self.clf_size, self.clf_t)
        order = np.argsort(-probs)[:top_k]
        preds = [Prediction(self.clf_classes[i], float(probs[i])) for i in order]

        if preds[0].probability < self.abstain_threshold:
            return CascadeResult(
                is_skin=True,
                p_skin=p_skin,
                predictions=preds,
                abstained=True,
                reason=(
                    f"Top prediction is only {preds[0].probability:.0%} confident, "
                    "which is too low to name a condition."
                ),
            )

        return CascadeResult(
            is_skin=True,
            p_skin=p_skin,
            predictions=preds,
            urgency=URGENCY.get(preds[0].label),
        )

    def explain(self, image: Image.Image, class_label: str | None = None) -> Image.Image:
        """Grad-CAM overlay for a class, showing where the classifier attended.

        Defaults to the predicted class. This is a saliency map -- it shows *where*
        the model looked, which is weak positive evidence and strong negative
        evidence (attention off-lesion would be a red flag). It cannot show *why*.
        """
        from dermai.eval.gradcam import explain as gradcam_explain  # noqa: PLC0415

        idx = self.clf_classes.index(class_label) if class_label in self.clf_classes else None
        overlay, _ = gradcam_explain(self.clf, image, self.clf_size, self.device, class_idx=idx)
        return overlay
