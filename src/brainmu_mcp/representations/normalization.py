"""Whole-context statistics attached to the tokens in an observation."""
from __future__ import annotations

import numpy as np

WINDOW_FEATURES = ("side_info", "window_mean", "window_log_scale")
SEGMENT_FEATURES = ("segment_stats", "segment_mean", "segment_log_scale", "segment_scale")
POOLING = ("Each distinct encoding context touched by selected tokens counts once per observation. "
           "Average valid values per channel after any log1p transform. "
           "Statistics cover full contexts and may include later signal.")


def check_expressions(names, available):
    if not names or isinstance(names, str):
        raise ValueError("Choose at least one representation.")
    seen = set()
    for name in names:
        parts = name.split("+") if isinstance(name, str) else []
        key = frozenset(parts)
        if not parts or len(key) != len(parts) or not key.issubset(available) or key in seen:
            raise ValueError(f"Use distinct representations from {', '.join(available)}. Join components with '+'.")
        if "side_info" in key and key.intersection(WINDOW_FEATURES[1:]):
            raise ValueError("Use side_info to include both window_mean and window_log_scale once.")
        if "segment_stats" in key and key.intersection(("segment_mean", "segment_log_scale")):
            raise ValueError("Use segment_stats to include both segment_mean and segment_log_scale once.")
        seen.add(key)
    return set().union(*seen)


def context_rows(indices, offsets, size):
    """Sparse observation-to-context membership, independent of patch counts."""
    from scipy.sparse import csr_matrix

    if (indices.dtype.kind not in "iu" or indices.shape != (offsets[-1],)
            or np.any(indices < 0) or np.any(indices >= size)):
        raise ValueError("Invalid token to encoding context mapping.")
    rows = csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(offsets) - 1, size), copy=True)
    rows.sum_duplicates()
    rows.data.fill(1.)
    return rows


def context_features(rows, means, scales, valid, *, archive):
    """Scale is raw for archives and already log1p transformed for native bundles."""
    if (means.ndim < 2 or means.shape != scales.shape or valid.shape != means.shape
            or valid.dtype.kind != "b" or means.shape[0] != rows.shape[1]
            or not np.isfinite(means[valid]).all() or not np.isfinite(scales[valid]).all()
            or np.any(scales[valid] < 0)):
        raise ValueError("Invalid encoding means, scales or channel validity.")
    count = rows @ valid.reshape(len(valid), -1)
    if np.any(count.sum(axis=1) == 0):
        raise ValueError("No valid normalization channels for one or more observations. Check coverage.")

    def pool(x):
        total = rows @ np.where(valid, x, 0.).reshape(len(x), -1)
        return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)

    joint, mean, log = (SEGMENT_FEATURES if archive else WINDOW_FEATURES)[:3]
    values = {mean: pool(means), log: pool(np.log1p(np.where(valid, scales, 0.)) if archive else scales)}
    values[joint] = np.column_stack([values[mean], values[log]])
    if archive:
        values["segment_scale"] = pool(scales)
    return values
