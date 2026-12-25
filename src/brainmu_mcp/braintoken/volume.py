"""Keep whole-run fMRI normalization while bounding the float64 workspace."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._braintoken import preprocess as pp
from .._braintoken._normalization import compute_std_floor
from ..representations.spatial import volume_geometry


@dataclass
class VolumeRun:
    run: np.ndarray
    stats: pp.VolumeStatistics
    tr_s: float
    pairs: np.ndarray | None
    t_start_s: float
    geometry: dict
    n_frames: int
    frame_indices: np.ndarray | None = None
    time_origin_source: str = "default_zero"

    @property
    def run_shape(self):
        return [self.n_frames, *self.run.shape[1:]]

    def source_pairs(self):
        """Map local slices to half-open indices on the original recording."""
        if self.pairs is None:
            return np.array([[0, self.n_frames]])
        if self.frame_indices is None:
            return self.pairs
        starts = self.frame_indices[self.pairs[:, 0]]
        return np.column_stack((starts, starts + np.diff(self.pairs, axis=1).ravel()))


def _volume_statistics(run: np.ndarray, template: np.ndarray) -> pp.VolumeStatistics:
    """Match pp.volume_statistics, including NumPy's temporal reduction order."""
    # The NPZ input is contiguous in C or Fortran order. Preserve that order
    # so the reduction over T uses the same summation method as the tokenizer.
    order = "F" if run.flags.f_contiguous else "C"
    flat = run.reshape(len(run), -1, order=order)
    maps = np.empty((3, flat.shape[1]), dtype=np.float64)
    # Aim for 8 MiB per scratch block. A single-column tail would make the
    # time axis contiguous and change the summation order for C-order data.
    blocks = max(1, min(flat.shape[1] // 2, (flat.size + 2**20 - 1) // 2**20))
    for src, dest in zip(np.array_split(flat, blocks, axis=1), np.array_split(maps, blocks, axis=1)):
        x = np.array(src, dtype=np.float64, order=order, copy=True)
        mean, std, peak = dest
        mean[:] = x.mean(axis=0)
        peak[:] = np.maximum(x.max(axis=0), -x.min(axis=0))
        x -= mean
        np.square(x, out=x)
        std[:] = np.sqrt(x.mean(axis=0))

    mean, std, peak = (a.reshape(template.shape, order=order) for a in maps)
    if not np.isfinite(peak).all():
        raise ValueError("Non-finite fMRI run. Check BOLD voxels and zero any missing background outside the brain.")
    # The mask, floor and global statistics belong to the complete run, even
    # when only a subset of its dynamic frames will be encoded.
    threshold = 1e-3 * float(peak[template].max())
    mask = template & (peak > threshold) & np.isfinite(mean) & np.isfinite(std)
    if not mask.any():
        raise ValueError("Empty fMRI brain mask after applying the run intensity threshold.")
    mean = np.where(mask, mean, 0.0)
    std = np.where(mask, std, 0.0)
    m, s = mean[mask], std[mask]
    global_mean = float(m.mean())
    return pp.VolumeStatistics(
        mean_volume=mean,
        std_volume=std,
        brain_mask=mask,
        std_floor=compute_std_floor(s, unit="au"),
        global_mean=global_mean,
        global_std=float(np.sqrt(np.mean(s * s + (m - global_mean) ** 2))),
    )


def _frame_pairs(z: Mapping, entry: Any, length: int) -> np.ndarray | None:
    if entry.representation == "static":
        if "frame_pairs" in z:
            raise ValueError("frame_pairs applies only to dynamic fMRI. Static maps summarize the entire run.")
        return None
    width = entry.canvas[0]
    if "frame_pairs" not in z:
        starts = np.arange(0, length, width, dtype=np.int64)
        return np.column_stack((starts, np.minimum(starts + width, length)))
    pairs = np.asarray(z["frame_pairs"])
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not pairs.size or pairs.dtype.kind not in "iu":
        raise ValueError("frame_pairs must be a non-empty integer array [W, 2] of [start, stop) frame indices.")
    starts, stops = pairs.T
    invalid = (starts < 0) | (stops > length) | (starts >= stops) | (stops - starts > width)
    if invalid.any():
        i = int(np.flatnonzero(invalid)[0])
        raise ValueError(f"frame_pairs row {i} must satisfy 0 <= start < stop <= {length} and stop - start <= {width}.")
    return pairs.astype(np.int64, copy=False)


def _excerpt(z, frames, mask, entry):
    """Use provided whole-run statistics. Group only consecutive acquired frames."""
    missing = [k for k in ("frame_indices", "n_frames", "mean_volume", "std_volume",
                            "std_floor", "global_mean", "global_std") if k not in z]
    if missing:
        raise ValueError(f"Provide frame indices and whole-run statistics. Missing {missing}.")
    if "frame_pairs" in z:
        raise ValueError("Use frame_indices for excerpts. frame_pairs selects windows from a complete run.")
    n = np.asarray(z["n_frames"])
    ids = np.asarray(z["frame_indices"])
    if (n.ndim or n.dtype.kind not in "iu" or not 0 < int(n) <= np.iinfo(np.int64).max
            or ids.dtype.kind not in "iu" or ids.shape != (len(frames),)
            or ids[0] < 0 or ids[-1] >= int(n) or (ids[1:] <= ids[:-1]).any()):
        raise ValueError("frame_indices must be strictly increasing integers in [0, n_frames), one per frame.")
    ids = ids.astype(np.int64, copy=False)
    mean, std = np.asarray(z["mean_volume"]), np.asarray(z["std_volume"])
    for name, field in (("mean_volume", mean), ("std_volume", std)):
        if field.shape != mask.shape or field.dtype.kind != "f" or not np.isfinite(field).all():
            raise ValueError(f"{name} must be a finite floating-point map on the source grid.")
    if (std < 0).any() or not all(np.isfinite(frame).all() for frame in frames):
        raise ValueError("Expected non-negative std_volume and finite fMRI frames.")
    scalars = {}
    for key in ("std_floor", "global_mean", "global_std"):
        value = np.asarray(z[key])
        if value.size != 1 or value.dtype.kind not in "iuf" or not np.isfinite(value.item()):
            raise ValueError(f"{key} must be one finite number.")
        scalars[key] = float(value.item())
    if scalars["std_floor"] <= 0 or scalars["global_std"] < 0:
        raise ValueError("Expected positive std_floor and non-negative global_std.")
    # BrainToken exports float32 maps and float64 scalars. Compare their
    # whole-run moments before combining the static and dynamic routes.
    m, s = mean[mask].astype(float), std[mask].astype(float)
    expected = dict(std_floor=compute_std_floor(s, unit="au"), global_mean=m.mean(),
                    global_std=np.sqrt(np.mean(s * s + (m - m.mean()) ** 2)))
    for key, value in expected.items():
        if not np.isclose(scalars[key], value, rtol=1e-5, atol=1e-8):
            raise ValueError(f"{key} disagrees with the whole-run maps and brain_mask.")
    stats = pp.VolumeStatistics(mean_volume=mean, std_volume=std, brain_mask=mask, **scalars)
    pairs = None
    if entry.representation == "dynamic":
        pairs = []
        start = 0
        for segment in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
            stop = start + len(segment)
            width = entry.canvas[0]
            pairs.extend((i, min(i + width, stop)) for i in range(start, stop, width))
            start = stop
        pairs = np.asarray(pairs, dtype=np.int64)
    return stats, pairs, int(n), ids


def prepare_volume_run(z: Mapping, entry: Any) -> VolumeRun:
    """Validate one run or an indexed excerpt with its original whole-run statistics."""
    excerpt = "frames" in z
    if excerpt and ("run" in z or "template_mask" in z):
        raise ValueError("Choose either run + template_mask or frames + brain_mask and whole-run statistics.")
    if not excerpt and any(k in z for k in ("frame_indices", "n_frames", "mean_volume", "std_volume")):
        raise ValueError("Use frames for indexed excerpts with statistics. A run must contain the complete recording.")
    key, mask_key = ("frames", "brain_mask") if excerpt else ("run", "template_mask")
    for field in (key, mask_key, "tr_s"):
        if field not in z:
            raise ValueError(f"Missing required key {field!r} for {entry.key}.")
    tr = np.asarray(z["tr_s"])
    source = next((field for field in ("t_start_s", "StartTime") if field in z), None)
    origin = np.asarray(z[source] if source else 0.0)
    for field, value in (("tr_s", tr), ("t_start_s", origin)):
        if value.size != 1 or value.dtype.kind not in "iuf" or not np.isfinite(value.item()):
            raise ValueError(f"{field} must be a finite scalar in seconds.")
    for field, expected in (("StartTime", origin), ("RepetitionTime", tr)):
        if field in z:
            observed = np.asarray(z[field])
            if (observed.size != 1 or observed.dtype.kind not in "iuf"
                    or not np.isclose(observed.item(), expected.item(), atol=1e-6, rtol=0)):
                raise ValueError(f"Check {field} against the supplied fMRI clock. Apply a timing offset only once.")
    tr_s = float(tr.item())
    if tr_s <= 0:
        raise ValueError("tr_s must be positive.")
    grid = (97, 115, 97) if entry.key.startswith("human/") else (102, 102, 102)
    mask = np.asarray(z[mask_key])
    if mask.shape != grid or mask.dtype.kind not in "biuf" or not ((mask == 0) | (mask == 1)).all() or not mask.any():
        raise ValueError(f"{mask_key} must be a non-empty binary brain mask on the {grid} template grid.")
    run = np.asarray(z[key])
    if run.ndim != 4 or run.shape[1:] != grid or not len(run) or run.dtype.kind not in "iuf":
        raise ValueError(f"{entry.key} requires a non-empty [T, X, Y, Z] {key} on the {grid} RAS grid, got {run.shape}.")
    geometry = volume_geometry(z, entry)
    mask = mask.astype(bool, copy=False)
    if excerpt:
        stats, pairs, n_frames, ids = _excerpt(z, run, mask, entry)
    else:
        pairs = _frame_pairs(z, entry, len(run))
        stats = _volume_statistics(run, mask)
        n_frames, ids = len(run), None
    frames = None if pairs is None else run[slice(*pairs[0])]
    pp.prepare_volume(entry, stats, frames=frames, tr_s=tr_s)
    return VolumeRun(run, stats, tr_s, pairs, float(origin.item()), geometry, n_frames, ids, source or "default_zero")
