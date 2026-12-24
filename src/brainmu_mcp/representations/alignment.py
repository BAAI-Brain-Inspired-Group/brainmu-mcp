"""Physical time in seconds. Map one recording to neural windows or a shared trial table."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..array_io import open_npz
from .bundle import bundle_file, read_manifest


@dataclass(frozen=True)
class Clock:
    source_s: float
    neural_s: float
    scale: float
    anchors: np.ndarray
    residual_s: float

    def map(self, seconds):
        return (np.asarray(seconds, dtype=np.float64) - self.source_s) * self.scale + self.neural_s

    def inverse(self, seconds):
        return (np.asarray(seconds, dtype=np.float64) - self.neural_s) / self.scale + self.source_s

    def summary(self, seconds):
        extrapolated = 0
        if len(self.anchors) >= 2:
            lo, hi = self.anchors[[0, -1], 0]
            extrapolated = int(np.count_nonzero((seconds < lo) | (seconds > hi)))
        return {
            "mode": ("shared", "offset", "affine")[min(len(self.anchors), 2)],
            "sync_points_s": self.anchors.tolist(),
            "scale": self.scale,
            "offset_s": self.neural_s - self.scale * self.source_s,
            "max_residual_s": self.residual_s,
            "extrapolated_points": extrapolated,
        }


def fit_clock(sync_points_s=None, max_residual_s=0.01) -> Clock:
    if not np.isfinite(max_residual_s) or max_residual_s < 0:
        raise ValueError("max_residual_s must be finite and non-negative.")
    if sync_points_s is None:
        return Clock(0., 0., 1., np.empty((0, 2)), 0.)
    points = np.asarray(sync_points_s, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points) or
            not np.isfinite(points).all() or (np.diff(points, axis=0) <= 0).any()):
        raise ValueError("sync_points_s needs increasing [source_s, neural_s] pairs in seconds on both clocks.")
    x, y = points.T
    # Center before fitting so Unix timestamps do not dominate the slope.
    dx, dy = x - x[0], y - y[0]
    u, v = dx - dx.mean(), dy - dy.mean()
    scale = float((u @ v) / (u @ u)) if len(points) > 1 else 1.
    delta = float(dy.mean() - scale * dx.mean())
    error = float(np.max(np.abs(dx * scale + delta - dy)))
    if not np.isfinite(error) or error > max_residual_s:
        raise ValueError(f"Clock residual {error:g} s exceeds {max_residual_s:g} s. Check sync pairs or split the run.")
    return Clock(float(x[0]), float(y[0]) + delta, scale, points, error)


def intervals(times, name="window_times_s"):
    a = np.asarray(times, dtype=np.float64)
    if (a.ndim != 2 or a.shape[1] != 2 or not len(a) or
            not np.isfinite(a).all() or np.any(a[:, 1] <= a[:, 0])):
        raise ValueError(f"{name} must contain finite [start_s, end_s) intervals of positive duration.")
    return a


def left_edge(t):
    # A time such as 0.696 + 3.0 can round just below the literal 3.696.
    # Treat differences within a nanosecond (or two clock ulps) as ties.
    return t - np.maximum(1e-9, 2 * np.abs(np.spacing(t)))


def pool_samples(values, timestamps_s, window_times_s):
    """Mean of observations in each half-open interval, preserving gaps."""
    ts = np.asarray(timestamps_s, dtype=np.float64)
    if ts.ndim != 1 or not np.isfinite(ts).all():
        raise ValueError("Provide finite timestamps_s [N].")
    x = _numeric_values(np.asarray(values), len(ts))
    if (np.diff(ts) < 0).any():
        # Paired bundles may list pre-sliced windows in arbitrary order.
        order = np.argsort(ts, kind="stable")
        ts, x = ts[order], x[order]
    edges = np.searchsorted(ts, left_edge(intervals(window_times_s)), side="left")
    return _means(x, edges), edges[:, 1] - edges[:, 0]


def _numeric_values(x, n):
    if x.ndim not in (1, 2) or len(x) != n or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("Provide numeric values [N] or [N,D] matching timestamps_s.")
    return x[:, None] if x.ndim == 1 else x


def _means(x, edges):
    pooled = np.full((len(edges), x.shape[1]), np.nan, dtype=np.result_type(x.dtype, np.float32))
    for i, (start, stop) in enumerate(edges):
        if stop > start:
            pooled[i] = x[start:stop].mean(axis=0, dtype=np.float64)
    return pooled


def save_result(path, **arrays):
    dest = Path(path).expanduser().resolve()
    if dest.suffix != ".npz":
        raise ValueError("Provide a new .npz output path.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as file:
        try:
            np.savez(file, **arrays)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
    return str(dest)


def _identifiers(z, key, shape, *, unique=True):
    ids = z[key]
    if (ids.shape != shape or ids.dtype.kind not in "iuU" or
            (ids.dtype.kind == "U" and np.any(np.char.strip(ids) == "")) or
            (unique and len(np.unique(ids)) != len(ids))):
        qualifier = "unique " if unique else ""
        raise ValueError(f"Provide {qualifier}non-empty integer or string {key} matching the timestamps.")
    return ids


def read_trials(path, relative, clock, ids=None):
    """Keep trial identity separate from a possibly repeated stimulus code."""
    with open_npz(Path(path).expanduser()) as z:
        onset = np.asarray(z["onset_s"], np.float64)
        if onset.ndim != 1 or not len(onset) or not np.isfinite(onset).all():
            raise ValueError("Provide finite onset_s [T].")
        labels = _identifiers(z, "trial_id", onset.shape)
        take = filter_ids(labels.astype(str), ids)
        data = dict(trial_id=labels[take], onset_s=clock.map(onset[take]))
        if "stimulus_id" in z:
            data["stimulus_id"] = _identifiers(z, "stimulus_id", onset.shape, unique=False)[take]
        for name in ("labels", "groups", "recording_ids", "fold"):
            if name in z:
                column = z[name]
                if column.shape != onset.shape or column.dtype.kind not in "biufU":
                    raise ValueError(f"Provide one {name} value per trial.")
                data[name] = column[take]
        if relative is None:
            if "duration_s" not in z:
                raise ValueError("Specify trial_window_s around each onset or supply positive duration_s.")
            durations = np.asarray(z["duration_s"], np.float64)
            if durations.shape != onset.shape:
                raise ValueError("duration_s must have one value per trial.")
            bounds = np.column_stack((data["onset_s"], clock.map(onset[take] + durations[take])))
        else:
            bounds = data["onset_s"][:, None] + intervals([relative], "trial_window_s")[0]
    return data, intervals(bounds, "trial intervals"), clock.summary(onset[take])


def filter_ids(labels, ids):
    if ids is None:
        return np.ones(len(labels), bool)
    names = np.asarray(ids, dtype=str)
    unknown = set(names) - set(labels)
    if not len(names) or unknown:
        raise ValueError(f"Unknown or empty trial_ids: {sorted(unknown)}.")
    return np.isin(labels, names)


def align_to_neural_windows(bundle_dir=None, samples_npz_path=None, output_npz_path=None, *, trials_npz_path=None,
                            trial_window_s=None, sync_points_s=None, max_residual_s=0.01):
    """Map each [start, end) window to original source rows. Trials use the reference clock."""
    if samples_npz_path is None or output_npz_path is None:
        raise ValueError("Provide samples_npz_path and a new output_npz_path.")
    if (bundle_dir is None) == (trials_npz_path is None):
        raise ValueError("Choose exactly one of bundle_dir or trials_npz_path.")
    if trials_npz_path is not None:
        data, times, _ = read_trials(trials_npz_path, trial_window_s, fit_clock())
    else:
        if trial_window_s is not None:
            raise ValueError("trial_window_s requires trials_npz_path.")
        root = Path(bundle_dir).expanduser().resolve()
        manifest = read_manifest(root)
        if manifest.get("clock_source") == "trial_order":
            raise ValueError("Independent trials have no recording clock. Supply window_times_s before alignment.")
        with open_npz(bundle_file(root, manifest, "tokens_and_side.npz")) as z:
            times = intervals(z["window_times_s"])
            data = {"trial_id": z["window_trial_id"]} if "window_trial_id" in z else {}

    clock = fit_clock(sync_points_s, max_residual_s)
    with open_npz(Path(samples_npz_path).expanduser()) as samples:
        ts = np.asarray(samples["timestamps_s"], dtype=np.float64)
        events = "event_id" in samples
        if ts.ndim != 1 or not np.isfinite(ts).all():
            raise ValueError("Provide finite timestamps_s [N].")
        if np.any(ts[1:] < ts[:-1]) or (not events and np.any(ts[1:] == ts[:-1])):
            raise ValueError("timestamps_s must increase within a recording. Only events can share timestamps.")
        mapped = ts if sync_points_s is None else clock.map(ts)
        edges = np.searchsorted(mapped, left_edge(times))
        counts = edges[:, 1] - edges[:, 0]
        summary = clock.summary(ts)
        report = {"status": "ok", "clock": summary, "n_windows": len(times),
                  "empty_windows": int(np.sum(counts == 0)),
                  "min_max_samples": [int(counts.min()), int(counts.max())]}
        if events:
            data.update(event_id=_identifiers(samples, "event_id", ts.shape), event_times_s=mapped)
            if "values" in samples:
                x = samples["values"]
                if x.ndim not in (1, 2) or len(x) != len(ts) or x.dtype.kind not in "biufU":
                    raise ValueError("Event values must be numeric or string [N] or [N,D].")
                data["event_values"] = x
            # Count distinct source rows even for overlapping or unsorted trials.
            uses = np.cumsum(np.bincount(edges[:, 0], minlength=len(ts) + 1)
                             - np.bincount(edges[:, 1], minlength=len(ts) + 1))[:-1]
            report.update(mode="events", unmatched_events=int((uses == 0).sum()), shared_events=int((uses > 1).sum()))
        elif "values" in samples:
            pooled = _means(_numeric_values(samples["values"], len(ts)), edges)
            data["targets"] = pooled
            data["target_meta_json"] = json.dumps({"targets": {"kind": "regression"}})
            report.update(mode="mean", nonfinite_windows=int((~np.isfinite(pooled).all(axis=1)).sum()))
        else:
            report["mode"] = "ranges"
        report["output_npz_path"] = save_result(output_npz_path, **data, sample_counts=counts, window_times_s=times,
                                               sample_ranges=edges, clock_json=json.dumps(summary))
    return report
