"""Time cells, spatial coordinates and normalization statistics for observed patches.

Each observed row carries the scaled mean, log scale ratio, validity indicator
and log standard deviation ratio. Use Prepared.to_physical to recover amplitudes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._normalization import compute_std_floor
from .preprocess import Prepared, PreprocessError, VolumeStatistics
from .registry import get_entry


@dataclass
class SideInfo:
    entry: str
    rate_hz: float
    cell_start_s: np.ndarray  # float64 [T_cells]
    cell_end_s: np.ndarray  # float64 [T_cells]
    rows: list | None = None  # canvas row names of this block (grid entries)
    row_offset: int = 0
    row_features: np.ndarray | None = None  # float32 [C, R, 4]
    row_valid: np.ndarray | None = None  # bool [C, R]
    group_log_scale: np.ndarray | None = None  # float32 [C]
    group_units: list | None = None  # [C] physical unit of each slot ("absent" if no row)
    coords: np.ndarray | None = None  # float32 [R, 3]
    coords_known: np.ndarray | None = None  # bool [R]
    tr_s: float | None = None
    static: dict | None = None  # original grid, mask and global statistics for fMRI
    subject: str | None = None
    session: str | None = None
    units: list | None = None  # [R] "session:row" ids (None rows without a unit)
    extra: dict = field(default_factory=dict)


def _row_features(prep: Prepared) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    w = prep.window
    group = np.asarray(w["window_group_scale"], np.float64)[:, :, 0]  # [C, 1]
    group = np.where(group > 0, group, 1.0)
    valid = np.asarray(w["window_row_valid"], bool)  # [C, R]
    mean = np.asarray(w["window_mean"], np.float64)[..., 0] / group
    ratio = np.maximum(np.asarray(w["window_scale"], np.float64)[..., 0] / group, 1e-12)
    std = np.maximum(np.asarray(w["window_row_std"], np.float64)[..., 0] / group, 1e-12)
    feats = np.stack([np.arcsinh(mean), np.log(ratio), valid.astype(np.float64), np.log(std)], -1)
    feats = np.where(valid[..., None], feats, 0.0).astype(np.float32)
    units = []
    for c in range(valid.shape[0]):
        seen = [u for u in (prep.physical_units[c] if prep.physical_units else []) if u != "absent"]
        units.append(seen[0] if seen else "absent")
    return feats, valid, np.log(group[:, 0]).astype(np.float32), units


def static_maps(stats: VolumeStatistics) -> dict:
    """Return two static fMRI maps on the original registered grid.

    Channel 0 holds the globally standardized temporal mean. Channel 1
    holds the clipped log of the voxel standard deviation relative to the
    median. Background values equal the minimum in each foreground map.
    """
    stats.validate()
    mean = np.asarray(stats.mean_volume, np.float32)
    std = np.asarray(stats.std_volume, np.float32)
    mask = np.asarray(stats.brain_mask, bool)
    floor = compute_std_floor(std[mask], unit="au")
    median = max(float(np.median(std[mask])), floor)
    x = np.stack(
        [
            (mean - float(stats.global_mean)) / max(float(stats.global_std), 1e-6),
            np.clip(np.log(np.maximum(std, floor) / median), -3, 3),
        ]
    ).astype(np.float32)
    for c in range(2):
        x[c][~mask] = float(x[c][mask].min()) if mask.any() else 0.0
    return dict(
        maps=x, mask=mask, global_mean=float(stats.global_mean), global_std=float(stats.global_std)
    )


def side_info(
    prep: Prepared,
    *,
    coords=None,
    subject=None,
    session=None,
    unit_rows: bool = False,
    volume_stats=None,
    tr_s=None,
) -> SideInfo:
    """Describe patch times, locations and normalization for one window.

    Map row names to (x, y, z) triples with coords. Missing or nonfinite
    triples are marked unknown. Use de-identified subject and session labels.
    With unit_rows=True and a session name, each row receives a session-local
    identifier. For fMRI, volume_stats supplies the static reference maps.
    """
    entry = get_entry(prep.entry)
    patch_t = int(entry.patch[0] if entry.layout == "volume_4d" else entry.patch[-1])
    rate = float(prep.rate_hz)
    n_cells = max(1, math.ceil(int(prep.n_time) / patch_t))
    start = float(prep.window_start_s) + np.arange(n_cells) * patch_t / rate
    info = SideInfo(
        entry=prep.entry,
        rate_hz=rate,
        cell_start_s=start,
        cell_end_s=start + patch_t / rate,
        subject=subject,
        session=session,
    )
    if entry.layout == "volume_4d":
        info.tr_s = float(tr_s) if tr_s is not None else (1.0 / rate if rate > 0 else None)
        if volume_stats is not None:
            info.static = static_maps(volume_stats)
        return info
    if not prep.window:
        raise PreprocessError(f"{prep.entry}: no window statistics on this observation")
    info.rows, info.row_offset = list(prep.rows), int(prep.row_offset)
    info.row_features, info.row_valid, info.group_log_scale, info.group_units = _row_features(prep)
    n_rows = info.row_valid.shape[1]
    xyz = np.zeros((n_rows, 3), np.float32)
    known = np.zeros(n_rows, bool)
    if coords:
        for i, name in enumerate(prep.rows):
            v = coords.get(name)
            if v is not None and np.shape(v) != (3,):
                raise PreprocessError(f"Expected three spatial coordinates for {name!r}")
            if v is not None and np.all(np.isfinite(v)):
                xyz[i], known[i] = np.asarray(v, np.float32), True
    info.coords, info.coords_known = xyz, known
    if unit_rows and session is not None:
        info.units = [f"{session}:{name}" for name in prep.rows] + [None] * (
            n_rows - len(prep.rows)
        )
    return info
