"""Plan physical intervals up front and prepare model canvases only on demand."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .. import _braintoken as bt
from .._braintoken import preprocess as pp
from .._braintoken._resampling import needs_antialias, transient_margin
from ..representations.spatial import sensor_geometry
from .joint import joint_metadata
from .validator import _behavior_unit, _groups, _scalar_float, _scalar_str
from .volume import VolumeRun, prepare_volume_run


def _clock_at(ts, indices, fs, end_s=None):
    """Convert fractional source sample positions to the acquisition clock."""
    pos = np.minimum(indices, len(ts))
    i = np.floor(pos).astype(np.int64)
    left = ts[np.minimum(i, len(ts) - 1)]
    right = ts[np.minimum(i + 1, len(ts) - 1)]
    last_period = 1 / fs if end_s is None else end_s - ts[-1]
    return np.where(i >= len(ts) - 1, ts[-1] + (pos - len(ts) + 1) * last_period, left + (pos - i) * (right - left))


@dataclass
class WindowPlan:
    times: np.ndarray
    prepare: Callable[[int], list[pp.Prepared]]
    rows: list[str]
    extra: dict[str, Any]
    continuous_grid: bool = False
    timestamps: np.ndarray | None = None
    sample_starts: np.ndarray | None = None

    source_hz: float | None = None
    end_s: float | None = None
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    def grid_warnings(self, window_s, stride_s, minimum_s):
        notes = []
        if self.extra["effective_stride_s"] is None:
            if window_s is not None or stride_s is not None:
                notes.append("Pre-sliced data use the supplied windows. window_s and stride_s were ignored.")
        else:
            for key, requested in (("window_s", window_s), ("stride_s", stride_s)):
                actual = self.extra["effective_" + key]
                if requested is not None and not math.isclose(actual, requested):
                    notes.append(f"Requested {key}={requested:g} s. The tokenizer limit and sample grid give {actual:g} s.")
            count = self.extra["n_partial_windows"]
            if count:
                notes.append(f"Retained partial windows ({count}/{len(self.times)}) shorter than the planned "
                             f"{self.extra['effective_window_s']:g} s. Check window_partial and window_times_s.")
        if minimum_s is not None:
            short = np.count_nonzero(self.times[:, 1] - self.times[:, 0] < minimum_s - 1e-6)
            if short:
                notes.append(f"Intervals shorter than the training minimum of {minimum_s:g} s account for "
                             f"{short}/{len(self.times)} windows.")
        return notes

    def token_times(self, w: int, columns: np.ndarray, patch: int, step: float) -> np.ndarray:
        t0, t1 = self.times[w]
        if self.source_hz is not None:
            ticks = columns.astype(np.float64)
            start = self.sample_starts[w]
            starts = _clock_at(self.timestamps, start + ticks * step * self.source_hz, self.source_hz, self.end_s)
            ends = np.minimum(t1, _clock_at(self.timestamps, start + (ticks + 1) * step * self.source_hz, self.source_hz, self.end_s))
        elif self.timestamps is not None:
            indices = self.sample_starts[w] + columns.astype(np.int64) * patch
            starts = self.timestamps[indices]
            stops = indices + patch
            ends = np.full(len(indices), t1)
            inside = stops < len(self.timestamps)
            ends[inside] = np.minimum(t1, self.timestamps[stops[inside]])
        else:
            starts = t0 + columns.astype(np.float64) * step
            ends = np.minimum(t1, starts + step)
        if not np.all(ends > starts):
            raise ValueError(f"Token outside window {w}. Check window_times_s, duration and sampling rate.")
        return np.column_stack((starts, ends))


def _explicit_times(z, count, origin, duration):
    if "window_times_s" in z:
        return np.asarray(z["window_times_s"], np.float64)
    edges = origin + np.arange(count + 1) * duration
    return np.column_stack((edges[:-1], edges[1:]))


def _sliced_info(z, duration):
    return {"clock_source": "window_times_s" if "window_times_s" in z else "trial_order",
            "effective_window_s": duration, "effective_stride_s": None}


def _continuous_info(arrays, width_s, step_s, partial):
    arrays["window_partial"] = partial
    return {"effective_window_s": width_s, "effective_stride_s": step_s,
            "n_partial_windows": int(partial.sum())}


def _behavior_plan(z, entry, origin, window_s, stride_s):
    data = z["data"]
    name = _scalar_str(z["variable"])
    unit = _behavior_unit(z, name)
    allow = bool(np.asarray(z.get("allow_excluded", False)).item())
    ts = np.asarray(z["timestamps_s"], np.float64) if data.ndim == 1 and "timestamps_s" in z else None
    hz = 1.0 / float(np.median(np.diff(ts))) if ts is not None else _scalar_float(z.get("fs"))
    if not hz or not math.isfinite(hz) or hz <= 0:
        raise ValueError("Behavior requires a positive rate or at least two valid timestamps.")
    arrays = {}
    if data.ndim == 2:
        times = _explicit_times(z, len(data), origin, data.shape[1] / hz)
        info = _sliced_info(z, data.shape[1] / hz)
    else:
        width = entry.canvas[-1]
        if window_s is not None:
            width = min(width, max(8, round(window_s * hz)))
        step = width if stride_s is None else max(1, round(stride_s * hz))
        starts = np.arange(0, max(1, len(data) - width + 1), step)
        tail = starts[-1] + step
        if starts[-1] + width < len(data) and tail < len(data):
            starts = np.append(starts, tail)
        ends = np.minimum(starts + width, len(data))
        info = _continuous_info(arrays, width / hz, step / hz, ends - starts < width)
        if ts is None:
            times = origin + np.column_stack((starts, ends)) / hz
        else:
            right = ts[np.minimum(ends, len(ts) - 1)].copy()
            right[ends == len(ts)] = _scalar_float(z.get("t_end_s"), ts[-1] + 1.0 / hz)
            times = np.column_stack((ts[starts], right))

    def prepare(i):
        # The tokenizer derives this same native rate from the full clock.
        # Avoid scanning that clock again for every window.
        if data.ndim == 2:
            x, start, n = data[i], 0, data.shape[1]
        else:
            x, start, n = data, int(starts[i]), int(ends[i] - starts[i])
        return [pp.prepare_behavior(entry, name, x, fs=hz, unit=unit, start_sample=start, n_time=n, allow_excluded=allow)]

    return WindowPlan(times, prepare, [name], {"variable": name, **info}, arrays=arrays, timestamps=ts,
                      sample_starts=starts if ts is not None else None)


def _volume_plan(entry, volume: VolumeRun):
    pairs = volume.pairs
    indices = volume.source_pairs()
    times = volume.t_start_s + indices * volume.tr_s

    def prepare(i):
        frames = None if pairs is None else volume.run[slice(*pairs[i])]
        return [pp.prepare_volume(entry, volume.stats, frames=frames, tr_s=volume.tr_s)]

    return WindowPlan(times, prepare, [], {
        **volume.geometry,
        **joint_metadata(volume),
        "brain_mask_voxels": int(volume.stats.brain_mask.sum()),
        "tr_s": volume.tr_s,
        "t_start_s": volume.t_start_s,
        "time_origin_source": volume.time_origin_source,
        "run_shape": volume.run_shape,
        "normalization_scope": "whole_run",
    }, arrays={"brain_mask": volume.stats.brain_mask, "frame_pairs": indices})


def _on_sample_grid(indices):
    """Use BrainToken's four-ULP tolerance for sample-to-time roundoff."""
    return np.abs(indices - np.rint(indices)) <= 4 * np.spacing(np.maximum(1., np.abs(indices)))


def _source_times(groups, spans, hz, times, origin, timestamps, end):
    """Enclose all source samples used for each window on its original clock."""
    starts, sizes = np.asarray(spans).T
    bounds = times.copy()
    for group in groups:
        fs = group.fs
        first = starts * fs
        if group.kind() in pp.NONCONTINUOUS:
            # Count conservation uses every source bin intersecting the output interval.
            fs = 1 / (group.bin_size_s or 1 / fs)
            edges = np.column_stack((starts, starts + sizes / hz)) * fs
            edges = np.where(_on_sample_grid(edges), np.rint(edges), edges)
            lo, hi = np.floor(edges[:, 0]), np.ceil(edges[:, 1])
        else:
            # window_resample filters from the first to the last interpolation neighbour
            # plus a transient margin on both sides. Native aligned reads bypass the filter.
            last = (starts + (sizes - 1) / hz) * fs
            margin = 0
            if needs_antialias(source_hz=fs, target_hz=hz):
                margin = transient_margin(source_hz=fs, target_hz=hz)
            elif fs == hz:
                aligned = _on_sample_grid(first)
                first = np.where(aligned, np.rint(first), first)
                last = np.where(aligned, first + sizes - 1, last)
            lo, hi = np.floor(first) - margin, np.ceil(last) + 1 + margin
        edges = np.clip(np.column_stack((lo, hi)), 0, group.data.shape[-1])
        source = origin + edges / fs if timestamps is None else _clock_at(timestamps, edges, fs, end)
        bounds[:, 0] = np.minimum(bounds[:, 0], source[:, 0])
        bounds[:, 1] = np.maximum(bounds[:, 1], source[:, 1])
    return bounds


def plan_windows(
    tok: bt.Tokenizer,
    z: Mapping[str, np.ndarray],
    entry_key: str,
    window_s: float | None = None,
    stride_s: float | None = None,
    rate_hz: float | None = None,
    volume: VolumeRun | None = None,
) -> WindowPlan:
    entry = tok.entry(entry_key)
    if entry.layout == "volume_4d":
        return _volume_plan(entry, volume or prepare_volume_run(z, entry))
    origin = _scalar_float(z.get("t_start_s"), 0.0)
    if entry_key == "behavior/continuous":
        return _behavior_plan(z, entry, origin, window_s, stride_s)

    groups = _groups(z, entry)
    sliced = groups[0].data.ndim == 3
    first = [replace(g, data=g.data[0]) for g in groups] if sliced else groups
    mapping, positions = pp._mapping(entry, first)
    extra, arrays = sensor_geometry(z, mapping, positions)
    clock = {}
    hz = float(rate_hz or pp.rate_resolution(entry, first)["effective_native_hz"])
    budget = tok.window_tokens(entry_key)
    maximum = pp.window_length(entry, n_rows=len(positions), rate_hz=hz, max_tokens=budget)
    duration = min(g.data.shape[-1] / g.fs for g in groups)

    if sliced:
        times = _explicit_times(z, len(groups[0].data), origin, duration)
        extra.update(_sliced_info(z, duration))
        n = max(1, round(duration * hz))
        if n > maximum:
            raise ValueError(f"Pre-sliced window exceeds the selected tokenizer limit of {maximum} samples.")

        def prepare(i):
            win = [replace(g, data=g.data[i]) for g in groups]
            return pp.prepare_grid(entry, win, rate_hz=hz, n_time=n, max_tokens=budget)
    else:
        width = maximum / hz if window_s is None else min(maximum / hz, window_s)
        width_samples = max(1, min(maximum, round(width * hz)))
        # Consecutive windows must share sample boundaries. Repeatedly adding
        # a nominal second at 10.049 Hz drifts off the measured sample grid.
        contiguous = stride_s is None or stride_s == width
        step = width_samples / hz if contiguous else max(1 / hz, stride_s)
        if contiguous and all(g.fs == hz for g in groups):
            length = min(g.data.shape[-1] for g in groups)
            starts = np.arange(0, length, width_samples)
            edges = np.column_stack((starts, np.minimum(starts + width_samples, length)))
            times = origin + edges / hz
            spans = [(int(a) / hz, int(b - a)) for a, b in edges]
        else:
            # Explicit overlaps and resampling can require fractional source positions.
            spans = []
            for i in range(math.ceil(duration / step)):
                start = i * step
                remaining = math.floor((duration - start) * hz + 1e-6)
                if remaining < 1:
                    break
                spans.append((start, min(remaining, width_samples)))
                if remaining <= width_samples and stride_s is None:
                    break
            if not spans:
                raise ValueError("The recording is shorter than one sample at the selected rate.")
            relative = np.array([(t, t + n / hz) for t, n in spans])
            times = origin + relative
            edges = relative * first[0].fs

        partial = np.fromiter((n < width_samples for _, n in spans), dtype=bool, count=len(spans))
        extra.update(_continuous_info(arrays, width_samples / hz, step, partial))
        if "timestamps_s" in z:
            ts = np.asarray(z["timestamps_s"], np.float64)
            fs = float(first[0].fs)
            end = _scalar_float(z.get("t_end_s"))
            times = _clock_at(ts, edges, fs, end)
            clock = dict(timestamps=ts, source_hz=fs, sample_starts=edges[:, 0], end_s=end)

        native = all(g.fs == hz and g.kind() not in pp.NONCONTINUOUS for g in groups)
        if not contiguous or any(g.fs != hz for g in groups):
            source = _source_times(groups, spans, hz, times, origin, clock.get("timestamps"), clock.get("end_s"))
            if not np.allclose(source, times, rtol=0, atol=1e-9):
                arrays["window_source_times_s"] = source
                extra["encoding_context"] = dict(
                    bounds="window_source_times_s",
                    max_seconds_before_start=float(np.max(times[:, 0] - source[:, 0])),
                    max_seconds_past_end=float(np.max(source[:, 1] - times[:, 1])),
                    reference="Source sample intervals including resampling. Use window_times_s for alignment.")

        def prepare(i):
            start, n = spans[i]
            win = groups
            # Crop before converting entire recordings to float32. Fractional
            # shifts, filters and count conservation need the source timeline.
            if native and _on_sample_grid(start * hz):
                offset = round(start * hz)
                win = [replace(g, data=g.data[:, offset:offset + n]) for g in groups]
                start = 0.0
            return pp.prepare_grid(entry, win, rate_hz=hz, window_start_s=start, n_time=n, max_tokens=budget)

    return WindowPlan(times, prepare, [str(pos) for pos in positions], extra, arrays=arrays,
                      continuous_grid=not sliced, **clock)
