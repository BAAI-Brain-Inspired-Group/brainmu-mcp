"""Anti-alias filtering and resampling for continuous and count-valued inputs."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .contracts import ContractError, require

#: Zero-phase sixth-order Butterworth filter at 90% of the target Nyquist frequency.
ANTIALIAS_ORDER = 6
ANTIALIAS_CUTOFF_RATIO = 0.9
#: Transient margin in samples, max(256, 8 × source rate / target rate).
TRANSIENT_MARGIN_MIN = 256
TRANSIENT_MARGIN_RATIO = 8
#: A bad source sample reaches an output point only through the zero-phase filter's
#: impulse response; the support radius is where the two-sided tail sum of |h| falls
#: below float32 machine epsilon, i.e. below what the float32 output can represent.
ANTIALIAS_SUPPORT_TAIL = float(np.finfo(np.float32).eps)

ResampleMode = Literal["interp_antialias", "count_conserve", "none"]


# --- Anti-aliasing -------------------------------------------------------------------


def needs_antialias(*, source_hz: float, target_hz: float) -> bool:
    """Apply only when downsampling a uniformly sampled source."""
    return target_hz < source_hz * (1.0 - 1e-9)


def transient_margin(*, source_hz: float, target_hz: float) -> int:
    return int(max(TRANSIENT_MARGIN_MIN, np.ceil(TRANSIENT_MARGIN_RATIO * source_hz / max(target_hz, 1e-9))))


@lru_cache(maxsize=1)
def antialias_min_samples() -> int:
    """Minimum segment length for zero-phase filtering, one above the SciPy padding length."""
    return _sosfiltfilt_padlen(butter(ANTIALIAS_ORDER, 0.5, btype="low", output="sos")) + 1


def _sosfiltfilt_padlen(sos: np.ndarray) -> int:
    """sosfiltfilt's default pad length (scipy: 3 x taps, taps = 2 x sections + 1 less the sections whose b2 and a2
    are both zero); a segment not longer than it cannot be filtered."""
    zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * (2 * sos.shape[0] + 1 - zeros)


def antialias(x: np.ndarray, *, source_hz: float, target_hz: float) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter and propagate failures."""
    require(x.ndim == 2, f"antialias: expected (C, T), got {x.shape}")
    require(source_hz > 0 and target_hz > 0, "antialias: sampling rates must be positive")
    wn = ANTIALIAS_CUTOFF_RATIO * target_hz / source_hz  # = 0.9·(f_t/2)/(f_s/2)
    require(0 < wn < 1, f"antialias: invalid normalized cutoff {wn:.4f} (source {source_hz} Hz, target {target_hz} Hz)")
    sos = butter(ANTIALIAS_ORDER, wn, btype="low", output="sos")
    padlen = _sosfiltfilt_padlen(sos)
    require(
        x.shape[1] > padlen,
        f"antialias: segment length {x.shape[1]} must exceed sosfiltfilt padlen {padlen} for zero-phase filtering",
    )
    try:
        return np.asarray(sosfiltfilt(sos, x.astype(np.float64, copy=False), axis=-1))
    except ValueError as exc:  # pragma: no cover - internal SciPy error
        raise ContractError(f"antialias failed: {exc}") from exc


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
    at a segment edge; zero for a channel with no finite sample). The filled values never
    reach the output: `window_resample` marks every output point whose filter support
    touches a bad sample as unobserved.
    """
    filled = segment.astype(np.float64, copy=True)
    index = np.arange(segment.shape[1], dtype=np.float64)
    for c in np.flatnonzero(bad.any(axis=1)):
        good = ~bad[c]
        filled[c, bad[c]] = np.interp(index[bad[c]], index[good], filled[c, good]) if good.any() else 0.0
    return filled


def _touched_by_bad(bad: np.ndarray, radius: int) -> np.ndarray:
    """`out[c, j]` is True when any sample of `bad[c]` lies within `radius` of `j`."""
    csum = np.concatenate([np.zeros((bad.shape[0], 1), np.int64), np.cumsum(bad, axis=1, dtype=np.int64)], axis=1)
    j = np.arange(bad.shape[1])
    lo, hi = np.maximum(j - radius, 0), np.minimum(j + radius + 1, bad.shape[1])
    return (csum[:, hi] - csum[:, lo]) > 0


# --- Continuous signal windowing and resampling ------------------------------------


@dataclass(slots=True)
class WindowResult:
    values: np.ndarray  # (C, n_out) float32
    time_mask: np.ndarray  # (n_out,) bool. False marks zero padding outside the record and excludes it from loss.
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
    """Extract a window from a continuous signal and resample it to target_hz.

    Filter only the window and its transient margins.
    Zero-pad samples outside the record with time_mask=False, keeping the rate fixed (short_record_policy=zero_pad).

    Non-finite source samples (QC-masked intervals) are local losses, not window losses.
    On the filtered path they are bridged before filtering and every output point whose
    filter support (`antialias_support_radius`) touches one is returned as NaN; the other
    outputs of the channel are finite and independent of the bad samples. On the unfiltered
    path an output is NaN only when its interpolation neighbours include a bad sample.
    Bad samples beyond the transient margin are outside the filtered segment and have no
    effect. Without bad samples the result is identical to the plain filter + interpolate.
    """
    require(x.ndim == 2, f"window_resample: expected (C, T), got {x.shape}")
    require(n_out > 0, "window_resample: n_out must be positive")
    require(source_hz > 0 and target_hz > 0, "window_resample: sampling rates must be positive")
    n_src = x.shape[1]

    t_out = t_start_s + np.arange(n_out, dtype=np.float64) / target_hz
    pos = (t_out - record_t0_s) * source_hz  # Source sample coordinates can be fractional or outside the record.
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


# --- Count resampling --------------------------------------------------------------


def resample_counts(
    counts: np.ndarray, *, src_edges: np.ndarray, dst_edges: np.ndarray
) -> np.ndarray:
    """Redistribute counts in proportion to bin overlap while preserving the total (uniform_density).

    Assuming uniform counts within each source bin, the count in [a, b) is
    `Σ_k counts[k] · |[a,b) ∩ [e_k, e_{k+1})| / (e_{k+1} − e_k)`.
    We evaluate the piecewise linear cumulative count at both edges in float64 and take the difference.
    Reject target bins outside the source interval to avoid extrapolation and padding.
    """
    counts = np.asarray(counts, dtype=np.float64)
    src_edges = np.asarray(src_edges, dtype=np.float64)
    dst_edges = np.asarray(dst_edges, dtype=np.float64)
    require(counts.ndim == 2, f"resample_counts: expected (C, n_bins), got {counts.shape}")
    # Clipping only corrects roundoff after redistribution of nonnegative inputs.
    require(not np.any(counts < 0),
            "resample_counts: expected nonnegative source counts")
    require(
        src_edges.ndim == 1 and src_edges.size == counts.shape[1] + 1,
        f"resample_counts: expected {counts.shape[1] + 1} source edges, got {src_edges.size}",
    )
    require(np.all(np.diff(src_edges) > 0), "resample_counts: src_edges must increase strictly")
    require(np.all(np.diff(dst_edges) > 0), "resample_counts: dst_edges must increase strictly")
    require(
        dst_edges[0] >= src_edges[0] - 1e-9 and dst_edges[-1] <= src_edges[-1] + 1e-9,
        f"resample_counts: target interval [{dst_edges[0]:.6f}, {dst_edges[-1]:.6f}] exceeds source coverage "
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
    """Window and resample counts. Zero-pad bins outside the record with time_mask=False."""
    src_edges = uniform_edges(counts.shape[1], bin_size_s=src_bin_size_s, t0_s=record_t0_s)
    dst_edges = t_start_s + np.arange(n_out + 1, dtype=np.float64) / target_hz
    inside = (dst_edges[:-1] >= src_edges[0] - 1e-9) & (dst_edges[1:] <= src_edges[-1] + 1e-9)
    values = np.zeros((counts.shape[0], n_out), dtype=np.float64)
    if inside.any():
        first, last = int(np.argmax(inside)), int(n_out - np.argmax(inside[::-1]))
        require(
            bool(inside[first:last].all()),
            "window_resample_counts: target bins leave gaps inside the record",
        )
        counts = np.asarray(counts, dtype=np.float64)
        missing = ~np.isfinite(counts)
        if missing.any():
            # QC-masked source bins are NaN. The cumulative-count resampler
            # would spread one NaN over every later bin; redistribute the
            # observed counts and mark any target bin touching a masked source
            # bin as unobserved instead.
            edges = dst_edges[first : last + 1]
            observed = resample_counts(np.where(missing, 0., counts), src_edges=src_edges, dst_edges=edges)
            touched = resample_counts(missing.astype(np.float64), src_edges=src_edges, dst_edges=edges) > 1e-12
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
