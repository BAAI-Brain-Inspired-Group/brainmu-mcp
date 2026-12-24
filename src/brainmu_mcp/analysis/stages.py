"""Task stage labels use seconds relative to the start of the first window."""
from __future__ import annotations

import numpy as np

from ..representations.alignment import intervals, left_edge


def window_axis(centers_s: np.ndarray) -> tuple[np.ndarray, str]:
    """Place heatmap cells at the observed times, or index unordered trial windows."""
    if len(centers_s) > 1 and (np.diff(centers_s) > 0).all():
        half = np.diff(centers_s) / 2
        edges = np.r_[centers_s[0] - half[0], centers_s[:-1] + half, centers_s[-1] + half[-1]]
        return edges, "Window center (s)"
    return np.arange(len(centers_s) + 1) - 0.5, "Window index"


def assign_stages(centers_s: np.ndarray, stages: list[dict] | None) -> tuple[np.ndarray, list[str]]:
    """Assign half-open stages, pooling repeated labels and leaving gaps as -1."""
    if not stages:
        return np.zeros(len(centers_s), dtype=int), ["Full Recording"]
    if not isinstance(stages, list) or any(
        not isinstance(s, dict) or not {"label", "start_s", "end_s"} <= s.keys() for s in stages
    ):
        raise ValueError("Each stage needs label, start_s and end_s.")
    bounds = intervals([[s["start_s"], s["end_s"]] for s in stages], "stages")
    labels = [str(s["label"]) for s in stages]
    indices = {name: i for i, name in enumerate(dict.fromkeys(labels))}
    order = np.argsort(bounds[:, 0])
    starts, ends = left_edge(bounds[order]).T
    if (starts[1:] < ends[:-1]).any():
        raise ValueError("Stage intervals overlap. Use disjoint [start_s, end_s) stages.")
    pos = np.searchsorted(starts, centers_s, side="right") - 1
    valid = (pos >= 0) & (centers_s < ends[pos])
    ids = np.array([indices[labels[i]] for i in order])
    return np.where(valid, ids[pos], -1), list(indices)
