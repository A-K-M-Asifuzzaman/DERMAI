"""Evaluation beyond accuracy: calibration, uncertainty, and confidence intervals.

A dermatology triage model is not judged by accuracy alone. Two properties matter
more for the thesis argument:

1. Calibration. If the model says 90% melanoma, it must be right ~90% of the time.
   An overconfident wrong answer is the failure mode that actually harms someone,
   and cross-entropy training with label smoothing does not give calibration for free.

2. Interval estimates. Rare classes here have as few as 41 real test images
   (Candidiasis). A point estimate on 41 samples has a confidence interval wide
   enough to swallow most claimed improvements, so every headline number is
   reported with a bootstrap CI.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict]]:
    """ECE with equal-width confidence bins.

    Returns the scalar ECE plus per-bin detail for a reliability diagram.
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == targets).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": lo, "hi": hi, "n": 0, "acc": None, "conf": None})
            continue
        acc, avg_conf = correct[mask].mean(), conf[mask].mean()
        ece += (n / len(conf)) * abs(acc - avg_conf)
        bins.append({"lo": lo, "hi": hi, "n": n, "acc": float(acc), "conf": float(avg_conf)})
    return float(ece), bins


def temperature_scale(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit a single temperature on held-out logits (Guo et al. 2017).

    One parameter, fitted on validation, applied at inference. It cannot change
    which class wins -- accuracy is untouched -- it only rescales confidence, so
    it is a free calibration improvement with no accuracy cost.
    """

    def nll(log_t: float) -> float:
        t = np.exp(log_t)  # keep T > 0 without a constrained optimiser
        p = softmax(logits / t)
        return float(-np.log(p[np.arange(len(targets)), targets] + 1e-12).mean())

    lo, hi = -3.0, 3.0
    for _ in range(80):  # golden-section search on log-temperature
        m1 = hi - (hi - lo) * 0.618
        m2 = lo + (hi - lo) * 0.618
        if nll(m1) < nll(m2):
            hi = m2
        else:
            lo = m1
    return float(np.exp((lo + hi) / 2))


def bootstrap_ci(
    targets: np.ndarray,
    preds: np.ndarray,
    metric: str = "balanced_acc",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 1337,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI over test samples. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    fn = {
        "balanced_acc": lambda t, p: balanced_accuracy_score(t, p),
        "macro_f1": lambda t, p: f1_score(t, p, average="macro"),
        "acc": lambda t, p: float((t == p).mean()),
    }[metric]

    point = fn(targets, preds)
    n = len(targets)
    stats_ = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        # A resample can omit a class entirely; sklearn warns and returns a value
        # computed over present classes, which is the standard behaviour here.
        stats_[i] = fn(targets[idx], preds[idx])
    lo, hi = np.percentile(stats_, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def mcnemar_test(targets: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Paired test for whether model B differs from model A on the same test set.

    The right test for ablations: the two models see identical images, so the
    samples are paired and an unpaired test would overstate the variance.
    """
    a_right, b_right = (pred_a == targets), (pred_b == targets)
    n01 = int((~a_right & b_right).sum())  # only B correct
    n10 = int((a_right & ~b_right).sum())  # only A correct
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0, "note": "models agree everywhere"}
    # Exact binomial: valid for small discordant counts, unlike the chi-square form.
    p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return {"n01": n01, "n10": n10, "p_value": p}
