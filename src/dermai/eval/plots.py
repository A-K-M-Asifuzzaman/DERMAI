"""Figures for the thesis.

Colour follows the project's data-viz rules rather than matplotlib defaults:

  * The confusion matrix is a *sequential* encoding -- continuous magnitude -- so it
    uses ONE hue ramped light->dark. Not `jet`, not `viridis`: a rainbow ramp implies
    category boundaries where the data has none, and makes the reader decode a hue
    legend to recover a number.
  * Categorical series take the fixed slot order, never a cycled default.
  * Grid and axes are recessive; the data is the only thing with contrast.

These render for print (thesis PDF), so there is no dark mode or hover layer here --
those apply to the web dashboard, which is a different surface.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Sequential blue ramp, steps 100 -> 700.
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
SEQ_CMAP = LinearSegmentedColormap.from_list("dermai_blue", BLUE_RAMP)

SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
CRITICAL = "#d03b3b"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": SECONDARY,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 130,
        }
    )


def confusion_matrix(
    cm: np.ndarray, classes: list[str], out: Path, title: str = "Confusion matrix (row-normalised)"
) -> None:
    apply_style()
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(7, n * 0.46), max(6, n * 0.42)))
    im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)

    ax.set_xticks(range(n), classes, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(n), classes, fontsize=7.5)
    ax.set_xlabel("predicted", fontsize=9)
    ax.set_ylabel("true", fontsize=9)
    ax.set_title(title, fontsize=11, pad=12, loc="left")

    # Label only cells carrying real mass. A number in all 441 cells is noise, and
    # the off-diagonal near-zeros are exactly what should recede.
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v >= 0.10:
                ax.text(
                    j, i, f"{v:.2f}".lstrip("0"),
                    ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if v > 0.55 else INK,
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("share of true class", fontsize=8, color=SECONDARY)
    cbar.ax.tick_params(labelsize=7, color=MUTED)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def reliability_diagram(bins_before: list[dict], bins_after: list[dict], ece_before: float,
                        ece_after: float, out: Path) -> None:
    """Two series -> a legend is mandatory; identity is never colour-alone."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 5))

    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
            label="perfect calibration", zorder=1)

    for bins, colour, label, ece in (
        (bins_before, SERIES[7], "uncalibrated", ece_before),
        (bins_after, SERIES[0], "temperature-scaled", ece_after),
    ):
        xs = [b["conf"] for b in bins if b["n"] > 0]
        ys = [b["acc"] for b in bins if b["n"] > 0]
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=f"{label} (ECE {ece:.3f})", zorder=3)

    ax.set_xlabel("mean predicted confidence", fontsize=9)
    ax.set_ylabel("observed accuracy", fontsize=9)
    ax.set_title("Reliability diagram", fontsize=11, loc="left", pad=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left")
    for t in leg.get_texts():
        t.set_color(SECONDARY)
    # Points below the diagonal are overconfident -- the dangerous direction here.
    ax.text(0.97, 0.03, "below the line = overconfident", ha="right", va="bottom",
            fontsize=7.5, color=MUTED, transform=ax.transAxes)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def per_class_recall(labels: list[str], recall: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                     support: np.ndarray, out: Path) -> None:
    """Single series -> no legend box; the title names it. CIs carry the uncertainty."""
    apply_style()
    order = np.argsort(recall)
    fig, ax = plt.subplots(figsize=(7, max(4, len(labels) * 0.30)))

    y = np.arange(len(labels))
    r = recall[order]
    err = np.vstack([r - lo[order], hi[order] - r])
    ax.barh(y, r, height=0.62, color=SERIES[0], zorder=2)
    ax.errorbar(r, y, xerr=err, fmt="none", ecolor=SECONDARY, elinewidth=1, capsize=2.5, zorder=3)

    ax.set_yticks(y, [f"{labels[i]}  (n={support[i]})" for i in order], fontsize=8)
    ax.set_xlabel("recall  (95% bootstrap CI)", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_title("Per-class recall on the held-out test set", fontsize=11, loc="left", pad=10)
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def skin_tone_disparity(tones: list[str], values: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                        support: np.ndarray, overall: float, out: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(tones))

    ax.bar(x, values, width=0.6, color=SERIES[0], zorder=2)
    ax.errorbar(x, values, yerr=np.vstack([values - lo, hi - values]), fmt="none",
                ecolor=SECONDARY, elinewidth=1, capsize=3, zorder=3)
    ax.axhline(overall, color=CRITICAL, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4,
               label=f"overall ({overall:.3f})")

    ax.set_xticks(x, [f"{t}\nn={support[i]}" for i, t in enumerate(tones)], fontsize=8)
    ax.set_ylabel("balanced accuracy", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Performance by estimated skin tone (ITA)", fontsize=11, loc="left", pad=10)
    ax.grid(axis="x", visible=False)
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(SECONDARY)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
