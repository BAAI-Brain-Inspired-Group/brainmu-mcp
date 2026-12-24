"""Side information: what the tokenizer's per-window normalization and canvas take away, given back in one place.

``side_info(prep, ...)`` returns, for one prepared observation, the six kinds of information a downstream model
needs alongside the tokens.

1. per canvas row (and slot) ``[asinh(mean / group scale), log(divisor / group scale), valid, log(std / group scale)]``
   -- ``mean`` = ``window_mean``, ``divisor`` = ``window_scale`` (after the floor), ``std`` = ``window_row_std``
   (before the floor), ``group scale`` = ``window_group_scale``; zeros on invalid rows;
2. ``log(window_group_scale)`` of every slot, in physical units, with the unit of each slot;
3. per canvas row the coordinates and whether they are known (given by the caller: the tokenizer does not see
   electrode positions; ``coords`` keyed by the canvas row name);
4. real time: the start and end of every time cell in seconds, the rate; for fMRI the repetition time;
5. fMRI: the static input of the run statistics (mean map standardized by the brain's global mean / std, log std
   map relative to the median, as the static branch reads it) and the global mean / std;
6. identity (given by the caller, de-identified): subject, session and, per row, a "session:row" unit id.

Physical values come back as ``physical_offset + physical_scale * decoded`` (``Prepared.to_physical``): the offset is
the row mean only for centred rows and 0 for scale-only rows (spike counts and rates, scale-only behaviour), and rate rows
read as counts per bin come back in Hz. ``window_mean`` / ``window_scale`` are side features, not the inverse.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .preprocess import Prepared, PreprocessError


@dataclass
class SideInfo:
    entry: str
    rate_hz: float
    cell_start_s: np.ndarray                  # float64 [T_cells]
    cell_end_s: np.ndarray                    # float64 [T_cells]
    rows: list | None = None                  # canvas row names of this block (grid entries)
    row_offset: int = 0
    row_features: np.ndarray | None = None    # float32 [C, R, 4]
    row_valid: np.ndarray | None = None       # bool [C, R]
    group_log_scale: np.ndarray | None = None  # float32 [C]
    group_units: list | None = None           # [C] physical unit of each slot ("absent" if no row)
    coords: np.ndarray | None = None          # float32 [R, 3]
    coords_known: np.ndarray | None = None    # bool [R]
    tr_s: float | None = None
    static: dict | None = None                # fMRI: maps [2, *canvas] float32, mask [*canvas] bool, global_mean, global_std
    subject: str | None = None
    session: str | None = None
    units: list | None = None                 # [R] "session:row" ids (None rows without a unit)
    extra: dict = field(default_factory=dict)


def _row_features(prep: Prepared) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    w = prep.window
    group = np.asarray(w["window_group_scale"], np.float64)[:, :, 0]             # [C, 1]
    group = np.where(group > 0, group, 1.0)
    valid = np.asarray(w["window_row_valid"], bool)                               # [C, R]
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


def static_maps(stats, entry=None) -> dict:
    """fMRI static input from run statistics: channel 0
    = (mean - global mean) / global std, channel 1 = clip(log(max(std, floor) / median std), -3, 3), inside the
    brain mask (outside: the in-mask minimum of the channel)."""
    from ._vendor.brainmu_core.statistics import compute_std_floor
    mean = np.asarray(stats.mean_volume, np.float32)
    std = np.asarray(stats.std_volume, np.float32)
    mask = np.asarray(stats.brain_mask, bool)
    floor = compute_std_floor(std[mask], unit="au")
    median = max(float(np.median(std[mask])), floor)
    x = np.stack([(mean - float(stats.global_mean)) / max(float(stats.global_std), 1e-6),
                  np.clip(np.log(np.maximum(std, floor) / median), -3, 3)]).astype(np.float32)
    for c in range(2):
        x[c][~mask] = float(x[c][mask].min()) if mask.any() else 0.0
    return dict(maps=x, mask=mask, global_mean=float(stats.global_mean), global_std=float(stats.global_std))


def side_info(prep: Prepared, *, coords=None, subject=None, session=None, unit_rows: bool = False,
              volume_stats=None, tr_s=None) -> SideInfo:
    """Side information of one prepared observation (see the module docstring).

    ``coords``: optional ``{canvas row name: (x, y, z)}``; rows without an entry (or with a non-finite entry) are
    marked unknown. ``subject`` / ``session``: de-identified ids (never raw ones). ``unit_rows``: give every row a
    ``"session:row"`` unit id (spikes, calcium). ``volume_stats`` / ``tr_s``: the run statistics and repetition time
    of an fMRI observation (static maps and global mean / std; real time)."""
    from ._vendor.data.registry import registry
    entry = registry()[prep.entry]
    patch_t = int(entry.patch[0] if entry.layout == "volume_4d" else entry.patch[-1])
    rate = float(prep.rate_hz)
    n_cells = max(1, math.ceil(int(prep.n_time) / patch_t))
    start = float(prep.window_start_s) + np.arange(n_cells) * patch_t / rate
    info = SideInfo(entry=prep.entry, rate_hz=rate, cell_start_s=start, cell_end_s=start + patch_t / rate,
                    subject=subject, session=session)
    if entry.layout == "volume_4d":
        info.tr_s = float(tr_s) if tr_s is not None else (1.0 / rate if rate > 0 else None)
        if volume_stats is not None:
            info.static = static_maps(volume_stats)
        return info
    if prep.window is None:
        raise PreprocessError(f"{prep.entry}: no window statistics on this observation")
    info.rows, info.row_offset = list(prep.rows), int(prep.row_offset)
    info.row_features, info.row_valid, info.group_log_scale, info.group_units = _row_features(prep)
    R = info.row_valid.shape[1]
    xyz = np.zeros((R, 3), np.float32)
    known = np.zeros(R, bool)
    if coords:
        for i, name in enumerate(prep.rows):
            v = coords.get(name)
            if v is not None and np.all(np.isfinite(v)):
                xyz[i], known[i] = np.asarray(v, np.float32), True
    info.coords, info.coords_known = xyz, known
    if unit_rows and session is not None:
        info.units = [f"{session}:{name}" for name in prep.rows] + [None] * (R - len(prep.rows))
    return info
