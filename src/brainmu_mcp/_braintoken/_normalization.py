"""Window statistics and scale floors in physical units."""

import numpy as np

from ._validation import require
from .registry import declared_units

STD_FLOOR_ABS = 1e-6
STD_FLOOR_REL = 0.05
# Reference amplitudes keep the absolute floor meaningful for SI units such as tesla.
STD_REFERENCE_SCALE = {
    "V": 1e-6,
    "uV": 1.0,
    "µV": 1.0,
    "T": 1e-15,
    "fT": 1.0,
    "T/m": 1e-13,
    "fT/cm": 1.0,
    "M": 1e-6,
    "uM": 1.0,
    "µM": 1.0,
    "Hz": 1.0,
    "count": 1.0,
    "dff": 1.0,
    "au": 1.0,
}


def compute_std_floor(std: np.ndarray, *, unit: str, valid: np.ndarray | None = None) -> float:
    """Combine a unit-specific floor with 5% of the median positive scale."""
    require(unit in STD_REFERENCE_SCALE, f"std floor: unknown unit {unit!r}")
    absolute = STD_FLOOR_ABS * STD_REFERENCE_SCALE[unit]
    sel = std if valid is None else std[valid]
    sel = sel[np.isfinite(sel) & (sel > 0)]
    if sel.size == 0:
        return absolute
    return float(max(absolute, STD_FLOOR_REL * float(np.median(sel))))


ROBUST_SCALE_PER_MAD = 1.4826


BEHAVIOR_NORMALIZES = ("center_scale", "scale_only", "robust_center_scale", "fixed_range")


def floor_unit(unit, *, behavior=False):
    """Use the arbitrary-unit floor for unspecified and auxiliary behavior units."""
    u = str(unit)
    if u == "provider_unspecified" or u.startswith("provider_unspecified@") or u.startswith("au@"):
        return "au"
    if behavior and u not in STD_REFERENCE_SCALE and u in declared_units():
        return "au"
    return u


ROBUST_STD_FRACTION = 1.0


BEHAVIOR_ABS_FLOOR = {"V": 1e-6}


def behavior_abs_floor(unit):
    """Absolute scale floor of a behavioral signal, or zero if unspecified."""
    return BEHAVIOR_ABS_FLOOR.get(str(unit), 0.0)


def window_row_stats(x, valid, *, center, min_count=2):
    """Return the mean, scale, count and validity of each row.

    A centered row uses its population standard deviation. Other rows
    use the root mean square about zero. A row with few valid samples
    keeps its own statistic but does not contribute to the group scale.
    """
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, bool)
    count = valid.sum(1)
    observed = np.where(valid, x, 0.0)
    mean = observed.sum(1) / np.maximum(count, 1)
    deviation = np.where(valid, x - mean[:, None], 0.0) if center else observed
    statistic = np.sqrt((deviation * deviation).sum(1) / np.maximum(count, 1))
    row_valid = count >= min_count
    return mean, statistic, count, row_valid


def window_row_robust_stats(x, valid, *, min_count=2):
    """Return the mean, median, scaled MAD, sample count and validity.

    The median is the offset for robust centering. Rows with no valid
    samples receive zero in all three statistics.
    """
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, bool)
    mean, _, count, row_valid = window_row_stats(x, valid, center=True, min_count=min_count)
    median = np.zeros(x.shape[0])
    statistic = np.zeros(x.shape[0])
    for i in np.flatnonzero(count > 0):
        samples = x[i, valid[i]]
        median[i] = np.median(samples)
        statistic[i] = ROBUST_SCALE_PER_MAD * np.median(np.abs(samples - median[i]))
    return mean, median, statistic, count, row_valid


def window_group_norm(statistic, row_valid, *, unit, behavior=False):
    """Estimate the median scale and its lower bound from valid, active rows."""
    statistic = np.asarray(statistic, np.float64)
    active = np.asarray(row_valid, bool) & np.isfinite(statistic) & (statistic > 0)
    floor = compute_std_floor(statistic, unit=floor_unit(unit, behavior=behavior), valid=active)
    group = float(np.median(statistic[active])) if active.any() else floor
    return group, float(floor)


def static_group_rms(x, valid):
    """Root mean square about zero of every valid sample (one time point, all rows)."""
    values = np.asarray(x, np.float64)[np.asarray(valid, bool)]
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.0


def static_group_norm(rms, *, unit):
    """Apply a common RMS scale to every row of a static observation."""
    floor = compute_std_floor(np.array([rms], np.float64), unit=floor_unit(unit))
    return (rms if rms > 0 else floor), float(floor)
