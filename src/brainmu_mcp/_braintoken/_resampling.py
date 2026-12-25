"""Mask-aware resampling of continuous recordings and binned counts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ._validation import PreprocessError, require

ANTIALIAS_ORDER = 6
ANTIALIAS_CUTOFF_RATIO = 0.9
TRANSIENT_MARGIN_MIN = 256
TRANSIENT_MARGIN_RATIO = 8
# Ignore the tail of the zero-phase filter once its absolute mass is below FP32 epsilon.
ANTIALIAS_SUPPORT_TAIL = float(np.finfo(np.float32).eps)

ResampleMode = Literal["interp_antialias", "count_conserve", "none"]


def needs_antialias(*, source_hz: float, target_hz: float) -> bool:
    """Low-pass continuous signals when reducing their sampling frequency."""
    return target_hz < source_hz * (1.0 - 1e-9)


def transient_margin(*, source_hz: float, target_hz: float) -> int:
    return int(
        max(
            TRANSIENT_MARGIN_MIN, np.ceil(TRANSIENT_MARGIN_RATIO * source_hz / max(target_hz, 1e-9))
        )
    )


@lru_cache(maxsize=1)
def antialias_min_samples() -> int:
    """Minimum number of samples needed for zero-phase filtering."""
    return _sosfiltfilt_padlen(butter(ANTIALIAS_ORDER, 0.5, btype="low", output="sos")) + 1


def _sosfiltfilt_padlen(sos: np.ndarray) -> int:
    """Reproduce the default padding length used by scipy.signal.sosfiltfilt."""
    zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * (2 * sos.shape[0] + 1 - zeros)


def antialias(x: np.ndarray, *, source_hz: float, target_hz: float) -> np.ndarray:
    """Apply a sixth-order Butterworth filter at 90% of the target Nyquist frequency."""
    require(x.ndim == 2, f"antialias: expected [channels, samples], received {x.shape}")
    require(source_hz > 0 and target_hz > 0, "antialias: sampling frequencies must be positive")
    wn = ANTIALIAS_CUTOFF_RATIO * target_hz / source_hz  # = 0.9·(f_t/2)/(f_s/2)
    require(
        0 < wn < 1,
        f"antialias: invalid cutoff {wn:.4f} for conversion from {source_hz} Hz to {target_hz} Hz",
    )
    sos = butter(ANTIALIAS_ORDER, wn, btype="low", output="sos")
    padlen = _sosfiltfilt_padlen(sos)
    require(
        x.shape[1] > padlen,
        f"antialias: need more than {padlen} samples, received {x.shape[1]}",
    )
    try:
        return np.asarray(sosfiltfilt(sos, x.astype(np.float64, copy=False), axis=-1))
    except ValueError as exc:
        raise PreprocessError(f"anti-aliasing filter failed: {exc}") from exc


@lru_cache(maxsize=64)
def antialias_support_radius(source_hz: float, target_hz: float) -> int:
    """Source samples on each side of an output point that the zero-phase filter still sees.

    The radius is read off the filter's own impulse response (a unit impulse through
    `antialias` in the interior of a long zero signal, where `sosfiltfilt` is linear and
    time-invariant): the smallest `L` with `2 * sum_{n > L} |h[n]| <= ANTIALIAS_SUPPORT_TAIL`.
    It never exceeds the transient margin, because samples beyond the margin are not
    part of the filtered segment at all.
    """
    margin = transient_margin(source_hz=source_hz, target_hz=target_hz)
    half = 4 * margin
    impulse = np.zeros((1, 2 * half + 1))
    impulse[0, half] = 1.0
    magnitude = np.abs(antialias(impulse, source_hz=source_hz, target_hz=target_hz)[0])
    tail = np.cumsum(magnitude[::-1])[::-1][half:]  # tail[n] = sum_{m >= n} |h[m]|
    radius = int(np.argmax(2.0 * tail[1:] <= ANTIALIAS_SUPPORT_TAIL))
    return min(max(radius, 1), margin)


def _fill_bad_samples(segment: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Copy of `segment` with non-finite samples replaced for filtering only.

    Each run of bad samples is bridged linearly between its finite neighbours (held flat
    at a segment edge, set to zero for a channel without finite samples). The filled values never
    reach the output: `window_resample` marks every output point whose filter support
    touches a bad sample as unobserved.
    """
    filled = segment.astype(np.float64, copy=True)
    index = np.arange(segment.shape[1], dtype=np.float64)
    for c in np.flatnonzero(bad.any(axis=1)):
        good = ~bad[c]
        filled[c, bad[c]] = (
            np.interp(index[bad[c]], index[good], filled[c, good]) if good.any() else 0.0
        )
    return filled


def _touched_by_bad(bad: np.ndarray, radius: int) -> np.ndarray:
    """`out[c, j]` is True when any sample of `bad[c]` lies within `radius` of `j`."""
    csum = np.concatenate(
        [np.zeros((bad.shape[0], 1), np.int64), np.cumsum(bad, axis=1, dtype=np.int64)], axis=1
    )
    j = np.arange(bad.shape[1])
    lo, hi = np.maximum(j - radius, 0), np.minimum(j + radius + 1, bad.shape[1])
    return (csum[:, hi] - csum[:, lo]) > 0


@dataclass(slots=True)
class WindowResult:
    values: np.ndarray  # (C, n_out) float32
    time_mask: np.ndarray
    antialiased: bool
    source_hz: float
    target_hz: float


def window_resample(
    x: np.ndarray,
    *,
    source_hz: float,
    target_hz: float,
    t_start_s: float,
    n_out: int,
    record_t0_s: float = 0.0,
    mode: ResampleMode = "interp_antialias",
) -> WindowResult:
    """Resample one window, retaining gaps in the input as missing observations.

    Filter only the window and a margin on either side. Bridge gaps before filtering,
    then mask all output samples reached by the filter response. Zero-pad outside
    the recording. The mask identifies which output times fall inside the recording.
    """
    require(x.ndim == 2, f"window_resample: expected [channels, samples], received {x.shape}")
    require(n_out > 0, "window_resample: n_out must be positive")
    require(
        source_hz > 0 and target_hz > 0, "window_resample: sampling frequencies must be positive"
    )
    n_src = x.shape[1]

    t_out = t_start_s + np.arange(n_out, dtype=np.float64) / target_hz
    pos = (t_out - record_t0_s) * source_hz
    # A sample-to-time round trip can miss the last integer by one ULP.
    # Snap only machine-level roundoff, preserving genuine fractional delays.
    nearest = np.rint(pos)
    tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(pos)))
    pos = np.where(np.abs(pos - nearest) <= tolerance, nearest, pos)
    inside = (pos >= 0.0) & (pos <= n_src - 1)

    values = np.zeros((x.shape[0], n_out), dtype=np.float64)
    applied = False
    bad = None
    if inside.any():
        if mode == "none" or not needs_antialias(source_hz=source_hz, target_hz=target_hz):
            src = x.astype(np.float64, copy=False)
            offset = 0
        else:
            margin = transient_margin(source_hz=source_hz, target_hz=target_hz)
            lo = int(max(0, np.floor(pos[inside].min()) - margin))
            hi = int(min(n_src, np.ceil(pos[inside].max()) + margin + 1))
            segment = x[:, lo:hi]
            bad = ~np.isfinite(segment)
            if bad.any():
                segment = _fill_bad_samples(segment, bad)
            else:
                bad = None
            src = antialias(segment, source_hz=source_hz, target_hz=target_hz)
            offset = lo
            applied = True
        local = pos[inside] - offset
        grid = np.arange(src.shape[1], dtype=np.float64)
        for c in range(x.shape[0]):
            values[c, inside] = np.interp(local, grid, src[c])
        if applied and bad is not None:
            rows = np.flatnonzero(bad.any(axis=1))
            touched = _touched_by_bad(bad[rows], antialias_support_radius(source_hz, target_hz))
            floor_ix = np.floor(local).astype(np.int64)
            upper_ix = np.minimum(floor_ix + 1, src.shape[1] - 1)
            lost = touched[:, floor_ix] | (touched[:, upper_ix] & (local > floor_ix))
            columns = np.flatnonzero(inside)
            for k, c in enumerate(rows):
                values[c, columns[lost[k]]] = np.nan

    return WindowResult(
        values=values.astype(np.float32),
        time_mask=inside,
        antialiased=applied,
        source_hz=source_hz,
        target_hz=target_hz,
    )


def resample_counts(
    counts: np.ndarray, *, src_edges: np.ndarray, dst_edges: np.ndarray
) -> np.ndarray:
    """Allocate counts by bin overlap using float64 cumulative sums."""
    counts = np.asarray(counts, dtype=np.float64)
    src_edges = np.asarray(src_edges, dtype=np.float64)
    dst_edges = np.asarray(dst_edges, dtype=np.float64)
    require(
        counts.ndim == 2, f"resample_counts: expected [channels, bins], received {counts.shape}"
    )
    require(not np.any(counts < 0), "resample_counts: source bins must contain nonnegative counts")
    require(
        src_edges.ndim == 1 and src_edges.size == counts.shape[1] + 1,
        f"resample_counts: expected {counts.shape[1] + 1} bin edges, received {src_edges.size}",
    )
    require(np.all(np.diff(src_edges) > 0), "resample_counts: src_edges must increase strictly")
    require(np.all(np.diff(dst_edges) > 0), "resample_counts: dst_edges must increase strictly")
    require(
        dst_edges[0] >= src_edges[0] - 1e-9 and dst_edges[-1] <= src_edges[-1] + 1e-9,
        f"resample_counts: requested interval [{dst_edges[0]:.6f}, {dst_edges[-1]:.6f}] exceeds the source interval "
        f"[{src_edges[0]:.6f}, {src_edges[-1]:.6f}]",
    )

    cum = np.concatenate([np.zeros((counts.shape[0], 1)), np.cumsum(counts, axis=1)], axis=1)
    e = np.clip(dst_edges, src_edges[0], src_edges[-1])
    k = np.clip(np.searchsorted(src_edges, e, side="right") - 1, 0, counts.shape[1] - 1)
    frac = (e - src_edges[k]) / (src_edges[k + 1] - src_edges[k])
    at_edge = cum[:, k] + counts[:, k] * frac
    out = np.diff(at_edge, axis=1)
    return np.maximum(out, 0.0)


def uniform_edges(n_bins: int, *, bin_size_s: float, t0_s: float = 0.0) -> np.ndarray:
    return t0_s + np.arange(n_bins + 1, dtype=np.float64) * bin_size_s


def window_resample_counts(
    counts: np.ndarray,
    *,
    src_bin_size_s: float,
    target_hz: float,
    t_start_s: float,
    n_out: int,
    record_t0_s: float = 0.0,
) -> WindowResult:
    """Resample counts on the covered interval. Mask partial and missing bins."""
    src_edges = uniform_edges(counts.shape[1], bin_size_s=src_bin_size_s, t0_s=record_t0_s)
    dst_edges = t_start_s + np.arange(n_out + 1, dtype=np.float64) / target_hz
    inside = (dst_edges[:-1] >= src_edges[0] - 1e-9) & (dst_edges[1:] <= src_edges[-1] + 1e-9)
    values = np.zeros((counts.shape[0], n_out), dtype=np.float64)
    if inside.any():
        first, last = int(np.argmax(inside)), int(n_out - np.argmax(inside[::-1]))
        require(
            bool(inside[first:last].all()),
            "window_resample_counts: expected a contiguous target interval",
        )
        counts = np.asarray(counts, dtype=np.float64)
        missing = ~np.isfinite(counts)
        if missing.any():
            # Missing source bins are NaN. The cumulative-count resampler
            # would spread one NaN over every later bin. Redistribute the
            # observed counts and mark any target bin touching a masked source
            # bin as unobserved instead.
            edges = dst_edges[first : last + 1]
            observed = resample_counts(
                np.where(missing, 0.0, counts), src_edges=src_edges, dst_edges=edges
            )
            touched = (
                resample_counts(missing.astype(np.float64), src_edges=src_edges, dst_edges=edges)
                > 1e-12
            )
            values[:, first:last] = np.where(touched, np.nan, observed)
        else:
            values[:, first:last] = resample_counts(
                counts, src_edges=src_edges, dst_edges=dst_edges[first : last + 1]
            )
    return WindowResult(
        values=values.astype(np.float32),
        time_mask=inside,
        antialiased=False,
        source_hz=1.0 / src_bin_size_s,
        target_hz=target_hz,
    )


def source_rate_hz(*, fs_nominal: float, bin_size_s: float | None) -> float:
    """Use the bin size to determine the native rate for counts."""
    return (1.0 / bin_size_s) if bin_size_s else fs_nominal


def resolve_rate(
    entry, *, source_hz, count_source_hz=None, has_count_source=None, pseudo_time=False
):
    """Clamp native rates to the supported range and prohibit upsampling of counts."""
    require(np.isfinite(source_hz) and source_hz > 0, "source_hz must be finite and positive")
    native = float(source_hz)
    special = (
        "pseudo_time"
        if pseudo_time
        else "native_TR"
        if entry.layout == "volume_4d"
        else "native_samples"
        if entry.resample == "none"
        else None
    )
    if special:
        return dict(
            policy="native",
            native_rate_hz=native,
            effective_native_hz=native,
            supported_rate_hz=None,
            native_clamped=False,
            clamp_reason=None,
            candidates_hz=[native],
            time_semantics=special,
        )
    bounds = tuple(entry.supported_rate_hz)
    require(len(bounds) == 2, f"{entry.key}: explicit supported rate range is missing")
    low, high = bounds
    modes = {entry.resample, *(slot.resample for slot in entry.slots)}
    require(has_count_source in (None, True, False), "invalid count-source mode")
    require(
        has_count_source is not False or count_source_hz is None, "contradictory count-source rate"
    )
    if count_source_hz is None and has_count_source is not False and "count_conserve" in modes:
        count_source_hz = native
    if count_source_hz is not None:
        require(
            np.isfinite(count_source_hz) and count_source_hz > 0, "invalid source count bin rate"
        )
        if count_source_hz < low:
            raise PreprocessError(
                f"{entry.key} requires at least {low} Hz. Cannot upsample counts from {count_source_hz} Hz."
            )
    effective = min(high, max(low, native))
    candidates = {float(v) for v in entry.rate_candidates if low <= v <= high and v <= native}
    candidates.add(effective)
    if count_source_hz is not None:
        candidates = {v for v in candidates if v <= count_source_hz}
        require(effective <= count_source_hz, "native rate exceeds count bin support")
    return dict(
        policy="native",
        native_rate_hz=native,
        effective_native_hz=effective,
        supported_rate_hz=list(bounds),
        native_clamped=effective != native,
        clamp_reason="below_minimum"
        if native < low
        else "above_maximum"
        if native > high
        else None,
        candidates_hz=sorted(candidates),
        time_semantics="continuous_seconds",
    )
