"""Per-window normalization operators for window_norm_v1."""
from functools import lru_cache

import numpy as np

from brainmu_tokenizer_v2._vendor.brainmu_core.statistics import STD_REFERENCE_SCALE, compute_std_floor


BEHAVIOR_TIME_TOLERANCE_S = 1e-9


def behavior_first_sample(ts, t):
    """Index of the first native Behavior sample at or after `t` seconds (within the tolerance)."""
    return int(np.searchsorted(ts, t - BEHAVIOR_TIME_TOLERANCE_S))


WINDOW_FIELDS = ('window_mean', 'window_row_std', 'window_scale', 'window_row_valid',
                 'window_group_scale', 'window_group_floor')


ROBUST_SCALE_PER_MAD = 1.4826


BEHAVIOR_NORMALIZES = ('center_scale', 'scale_only', 'robust_center_scale', 'fixed_range')


@lru_cache(1)
def _behavior_declared_units():
    from brainmu_tokenizer_v2._vendor._behavior_shim import declared_units
    return declared_units()


def floor_unit(unit, *, behavior=False):
    """Unit passed to `compute_std_floor`.

    Units that only say "arbitrary" (`provider_unspecified`, and the per-source `au@…` /
    `provider_unspecified@…` evaluation labels) take the `au` absolute floor. For Behavior rows,
    the physical source units the vocabularies declare outside the signal unit table (`cm/s`, `px`, `%`)
    also take the reference scale 1 of `au`: the floor is a numerical regularizer only. Any other
    unit is passed through, so an undeclared unit still fails closed in `compute_std_floor`.
    """
    u = str(unit)
    if u == 'provider_unspecified' or u.startswith('provider_unspecified@') or u.startswith('au@'):
        return 'au'
    if behavior and u not in STD_REFERENCE_SCALE and u in _behavior_declared_units():
        return 'au'
    return u


ROBUST_STD_FRACTION = 1.0


BEHAVIOR_ABS_FLOOR = {'V': 1e-6}


def behavior_abs_floor(unit):
    """Absolute scale floor of a Behavior row (0 for units without one)."""
    return BEHAVIOR_ABS_FLOOR.get(str(unit), 0.)


def window_row_stats(x, valid, *, center, min_count=2):
    """Per-row window statistics on physical values (float64).

    Returns `(mean, statistic, count, row_valid)`. `mean` is the true mean of the valid samples
    of every row (0 without samples) whether or not the row is centered; `statistic` is the
    standard deviation (population, ddof 0) of a centered row and the root mean square about
    zero otherwise (0 without samples). Rows with fewer than `min_count` valid samples are not
    `row_valid` and never enter group quantities, but keep their own statistic as a scale
    candidate, so a lone sample of an uncentered row is not divided by the bare floor.
    """
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, bool)
    count = valid.sum(1)
    observed = np.where(valid, x, 0.)
    mean = observed.sum(1) / np.maximum(count, 1)
    deviation = np.where(valid, x - mean[:, None], 0.) if center else observed
    statistic = np.sqrt((deviation * deviation).sum(1) / np.maximum(count, 1))
    row_valid = count >= min_count
    return mean, statistic, count, row_valid


def window_row_robust_stats(x, valid, *, min_count=2):
    """Per-row robust window statistics on physical values (float64), for `robust_center_scale`.

    Returns `(mean, median, statistic, count, row_valid)`: `mean` is the true mean of the valid
    samples (reported as `window_mean`, as for every row); `median` is the offset that is
    subtracted; `statistic` is 1.4826 x the median absolute deviation about that median, never
    clipped, so a burst does not inflate the scale. Rows without valid samples report 0.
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
    """`(group_scale, floor)` of one sensor group × slot population.

    floor = `compute_std_floor` over the active rows (valid, finite, > 0) = max(unit absolute
    floor, 0.05 × median active row statistic); group scale = median active row statistic, or the
    floor when no row is active. Silent rows never pull the median toward zero.
    """
    statistic = np.asarray(statistic, np.float64)
    active = np.asarray(row_valid, bool) & np.isfinite(statistic) & (statistic > 0)
    floor = compute_std_floor(statistic, unit=floor_unit(unit, behavior=behavior), valid=active)
    group = float(np.median(statistic[active])) if active.any() else floor
    return group, float(floor)


def static_group_rms(x, valid):
    """Root mean square about zero of every valid sample (one time point, all rows)."""
    values = np.asarray(x, np.float64)[np.asarray(valid, bool)]
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.


def static_group_norm(rms, *, unit):
    """Static response window: the group rms is every row's scale, floored like a row group."""
    floor = compute_std_floor(np.array([rms], np.float64), unit=floor_unit(unit))
    return (rms if rms > 0 else floor), float(floor)
