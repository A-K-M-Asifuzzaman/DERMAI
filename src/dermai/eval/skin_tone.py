"""Estimate skin tone per image via Individual Typology Angle (ITA).

Why
---
Dermatology AI has a well-documented failure mode: training corpora are dominated
by lighter skin (ISIC and HAM10000 are overwhelmingly Fitzpatrick I-III), and
models trained on them underperform on darker skin -- on exactly the populations
already underserved by dermatology. A thesis that reports one aggregate accuracy
hides this completely.

Neither archive ships Fitzpatrick labels, so we estimate tone from pixels. ITA is
the standard image-based proxy (Chardon et al. 1991; used for this purpose by
Groh et al. in the Fitzpatrick17k work):

    ITA = arctan((L* - 50) / b*) * 180/pi

computed in CIELab, then binned into tone categories. Higher ITA = lighter skin.

Honest limitations -- state these in the write-up rather than let a reviewer find them:
  * ITA measures the *photograph*, not the person. White balance, illumination and
    camera pipeline all shift it, and none of these datasets are colour-calibrated.
  * The skin mask below is a chrominance heuristic, not a segmentation model. It
    will admit some background and reject some skin.
  * ITA collapses under strong erythema or pigmentation -- inflamed or heavily
    pigmented lesions read darker regardless of constitutive tone. We mitigate by
    taking the median over masked pixels (robust to a lesion occupying a minority
    of the frame) but it cannot be fully removed.
  * Therefore: treat these strata as a coarse, noisy audit signal that reveals
    large disparities, not as ground-truth Fitzpatrick labels.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage import color

# Chardon's ITA boundaries, ordered light -> dark.
ITA_BINS: list[tuple[str, float, float]] = [
    ("very_light", 55.0, np.inf),
    ("light", 41.0, 55.0),
    ("intermediate", 28.0, 41.0),
    ("tan", 10.0, 28.0),
    ("brown", -30.0, 10.0),
    ("dark", -np.inf, -30.0),
]


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Chrominance-based skin mask (YCbCr rule of thumb).

    Deliberately simple and dataset-agnostic. A learned segmenter would be more
    accurate but would add a second model -- and its own biases -- to a measurement
    whose whole purpose is auditing bias.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    # Drop blown highlights and crushed shadows: their Lab values are unreliable.
    return mask & (y > 30) & (y < 240)


def estimate_ita(path: str, min_pixels: int = 500) -> float | None:
    """Median ITA over masked skin pixels, or None if too little skin is found."""
    try:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
    except Exception:
        return None

    mask = skin_mask(rgb)
    if mask.sum() < min_pixels:
        return None

    lab = color.rgb2lab(rgb / 255.0)
    L = lab[..., 0][mask]
    B = lab[..., 2][mask]

    # b* near zero blows up the arctan; drop those pixels rather than clamp, which
    # would bias the median toward +/-90.
    ok = np.abs(B) > 1e-3
    if ok.sum() < min_pixels:
        return None

    ita = np.degrees(np.arctan((L[ok] - 50.0) / B[ok]))
    # Median, not mean: robust to a lesion or background patch surviving the mask.
    return float(np.median(ita))


def ita_to_bin(ita: float | None) -> str:
    if ita is None or not np.isfinite(ita):
        return "unknown"
    for name, lo, hi in ITA_BINS:
        if lo <= ita < hi:
            return name
    return "unknown"
