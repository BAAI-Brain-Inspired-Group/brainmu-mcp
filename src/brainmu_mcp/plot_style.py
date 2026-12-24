from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Shared colors for signals, model outputs and reference traces.
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "purple": "#6A51A3",
    "amber": "#E69F00",
    "slate": "#4A5568",
    "light_gray": "#E2E8F0",
    "bad_red": "#C53030",
}

STAGE_COLORS = ["#EDF2F7", "#EBF8FF", "#E6FFFA", "#FAF5FF", "#FFFAF0"]


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#2D3748",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#EDF2F7",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E0",
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.2,
        }
    )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_stage_spans(
    ax: plt.Axes,
    stages: Sequence[dict] | None,
    *,
    shade: bool = True,
    label_top: bool = True,
) -> None:
    if not stages:
        return
    ylo, yhi = ax.get_ylim()
    yr = yhi - ylo
    for idx, st in enumerate(stages):
        t0 = float(st["start_s"])
        t1 = float(st["end_s"])
        name = str(st.get("label", f"Stage {idx}"))
        if shade:
            ax.axvspan(t0, t1, color=STAGE_COLORS[idx % len(STAGE_COLORS)], alpha=0.55, zorder=0)
        if idx > 0:
            ax.axvline(t0, color="#4A5568", ls="--", lw=1.0, alpha=0.8, zorder=4)
        if label_top:
            ax.text(
                0.5 * (t0 + t1),
                yhi - 0.04 * yr,
                name,
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#2D3748",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E0", alpha=0.88),
                zorder=5,
            )
