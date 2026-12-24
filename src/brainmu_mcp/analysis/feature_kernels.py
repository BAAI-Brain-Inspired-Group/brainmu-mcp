"""Token pooling and kernel calculations shared by prediction and descriptive comparisons."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ..representations.bundle import bundle_file

STAGES = ("encoder_features", "prequant", "ids", "codevec", "decoder_features")


def linear_gram(x):
    """Bound temporary float64 storage even for wide, memory-mapped embeddings."""
    x = x.reshape(len(x), -1)
    result = np.zeros((len(x), len(x)))
    width = max(1, (4 << 20) // len(x))
    for start in range(0, x.shape[1], width):
        part = np.ascontiguousarray(x[:, start:start + width], dtype=np.float64)
        result += part @ part.T
    if not np.isfinite(result).all():
        raise ValueError("Features must be finite.")
    return result


def id_gram(ids, axes):
    """Sparse categorical frequencies within each retained position and codebook."""
    n, s, t, books = ids.shape
    if not books or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 4096:
        raise ValueError("Expected integer indices into 4096-entry codebooks.")
    groups = np.arange((1 if 1 in axes else s) * (1 if 2 in axes else t) * books)
    groups = groups.reshape(1 if 1 in axes else s, 1 if 2 in axes else t, books)
    _, columns = np.unique(ids.astype(np.int64, copy=False) + 4096 * groups, return_inverse=True)
    size = s * t * books
    values = np.full(n * size, groups.size / size)
    design = csr_matrix((values, columns.ravel(), np.arange(0, n * size + 1, size)))
    design.sum_duplicates()
    return (design @ design.T).toarray()


def stage_values(root, manifest, z, shape, stage):
    if stage == "ids":
        x = z["ids_flat"]
    elif manifest.get("selection"):
        if stage not in z:
            raise ValueError(f"Include {stage} in select_neural_tokens before requesting this readout.")
        x = z[stage]
    elif stage == "codevec" and "codebook_normalized" in z:
        from ..brainrosetta.archive import lookup

        x = lookup(z["codebook_normalized"], z["ids_flat"])
    else:
        x = np.load(bundle_file(root, manifest, stage + "_flat.npy"), mmap_mode="r")
    if x.ndim != 2 or len(x) != np.prod(shape):
        raise ValueError(f"Check {stage} token count and dimensions.")
    return x.reshape(*shape, -1)


def token_ranges(z):
    n, total = len(z["window_times_s"]), len(z["coordinates_flat"])
    bounds = z["window_token_offsets"]
    if (bounds.shape != (n + 1,) or bounds.dtype.kind not in "iu"
            or bounds[0] != 0 or bounds[-1] != total or np.any(bounds[1:] <= bounds[:-1])):
        raise ValueError("Expected nonempty, consecutive token ranges for every window.")
    return bounds.astype(np.int64)


def pooled_features(x, offsets, categorical):
    """Reduce each window independently. This does not require matching patch grids."""
    count = np.diff(offsets)
    if not categorical:
        values = np.add.reduceat(x, offsets[:-1], axis=0, dtype=np.float64) / count[:, None]
        return values
    books = x.shape[1]
    if not books or x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= 4096:
        raise ValueError("Expected integer indices into 4096-entry codebooks.")
    columns = (x + np.arange(books) * 4096).ravel()
    values = np.repeat(1. / count, count * books)
    design = csr_matrix((values, columns, offsets * books), shape=(len(count), books * 4096))
    design.sum_duplicates()
    return design


def feature_gram(values):
    return (values @ values.T).toarray() if isinstance(values, csr_matrix) else linear_gram(values)


def side_kernel(side, train, weights):
    """Standardize columns in their own units. Impute missing values with training means."""
    valid = np.isfinite(side[train])
    w = valid * weights[:, None]
    mass = w.sum(axis=0)
    w /= np.where(mass > 0, mass, 1)
    mean = (w * np.nan_to_num(side[train])).sum(axis=0)
    x = np.nan_to_num(side - mean)
    scale = np.sqrt((w * x[train] ** 2).sum(axis=0))
    use = scale > np.finfo(float).eps * 16 * (np.max(np.abs(x[train]), axis=0) + np.abs(mean))
    if not use.any():
        return None
    x = x[:, use] / scale[use]
    return x @ x[train].T


def centered_kernel(kernel, train, weights):
    k = kernel[:, train]
    center = k @ weights
    k = k - center[:, None] - center[train] + center[train] @ weights
    scale = np.diag(k[train]) @ weights
    if scale <= np.finfo(float).eps * 16 * np.max(np.diag(kernel)[train]):
        return None
    return k / scale
