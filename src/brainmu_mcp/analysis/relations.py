"""Descriptive comparisons on matched observations, without fitting an outcome."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from ..array_io import open_npz
from ..representations.bundle import bundle_file, read_manifest
from ..representations.normalization import SEGMENT_FEATURES, WINDOW_FEATURES, check_expressions
from ..representations.selection import selection_rows
from .feature_kernels import (
    STAGES,
    centered_kernel,
    feature_gram,
    pooled_features,
    side_kernel,
    stage_values,
    token_ranges,
)
from .features import load_features, observation_context
from .observations import normalization, paired_predictors, saved_rows


def _components(z, root, manifest, names, paired):
    offsets = token_ranges(z)
    parts = check_expressions(names, (*STAGES, *WINDOW_FEATURES, *SEGMENT_FEATURES, *paired))
    values, context = normalization(z, manifest, parts, offsets, cv=None)
    for name in parts.intersection(STAGES):
        tokens = stage_values(root, manifest, z, (int(offsets[-1]),), name)
        values[name] = pooled_features(tokens, offsets, name == "ids")
    values.update(paired_predictors(paired, z, manifest))
    return values, dict(context, entry=manifest.get("entry"), clock_source=manifest.get("clock_source"),
                        unit="trial" if "window_trial_id" in z else "window")


def _geometry(values, parts, n):
    """Give each varying block unit total variance, as in a pooled readout."""
    rows, weights = np.arange(n), np.full(n, 1. / n)
    total = np.zeros((n, n))
    for name in parts:
        x = values[name]
        if name in STAGES:
            if name != "ids":
                # Remove large offsets before forming a dense Gram matrix.
                x = np.asarray(x, dtype=float) - x[0]
                x -= x.mean(axis=0)
            block = centered_kernel(feature_gram(x), rows, weights)
        else:
            block = side_kernel(x, rows, weights)
            if block is not None:
                block /= np.trace(block) / n
        if block is None:
            raise ValueError(f"{name} has no variation across these observations.")
        total += block
    # Rank distances once per expression, excluding the diagonal and duplicate pairs.
    diag = np.diag(total)
    dist = squareform(diag[:, None] + diag - 2 * total, checks=False)
    # Preserve ties in categorical histograms despite centering roundoff.
    dist = np.round(dist / dist.max(), 12) if dist.max() > 0 else dist
    if np.ptp(dist) == 0:
        ranks = None
    else:
        ranks = rankdata(dist)
        ranks -= ranks.mean()
        ranks /= np.linalg.norm(ranks)
    total /= np.linalg.norm(total)
    # U-center off-diagonal entries. Their normalized inner product is the
    # ratio of unbiased HSIC estimates. Degenerate estimates have no ratio.
    u = total.copy()
    np.fill_diagonal(u, 0)
    means = u.sum(axis=0) / (n - 2)
    u -= means[:, None]
    u -= means[None, :]
    u += means.sum() / (n - 1)
    np.fill_diagonal(u, 0)
    scale = np.linalg.norm(u)
    return total, ranks, u / scale if scale > 1e-12 else None


def relate_neural_representations(source_path, representations, paired_npz_paths=None, feature_window=None):
    path = Path(source_path).expanduser().resolve()
    paired = paired_npz_paths or {}
    measurements = set(paired)
    if len(representations) < 2:
        raise ValueError("Choose at least two representations.")
    requested = {part for name in representations for part in name.split("+")}
    if any(not k.isidentifier() or k in (*STAGES, *WINDOW_FEATURES, *SEGMENT_FEATURES)
           or k not in requested for k in paired):
        raise ValueError("Use distinct predictor names in paired_npz_paths and include them in representations.")
    manifest = read_manifest(path) if path.is_dir() else None
    file = bundle_file(path, manifest, "tokens_and_side.npz") if manifest is not None else path
    with open_npz(file) as z:
        if "feature_info_json" in z:
            info, window, ids, _, fold, values = load_features(z, feature_window, requested)
            fields = info["windows"][window]
            if set(fields).intersection(paired):
                raise ValueError("Use a new name for each attached predictor.")
            check_expressions(representations, (*fields, *paired))
            report = json.loads(z["readout_json"].item())
            measurements.update(report.get("paired_features", {}))
            values.update(paired_predictors(paired, saved_rows(z), report, recording_ids=z.get("recording_ids")))
            context = dict(observation_context(report), feature_window=window, rows_sha256=info["rows_sha256"],
                           n_training_only=int((fold < 0).sum()))
            n = len(ids)
        else:
            if feature_window is not None:
                raise ValueError("feature_window requires a saved readout.")
            if manifest is None:
                if "readout_json" in z:
                    raise ValueError("No saved features. Use the source bundle or export_features=true.")
                manifest, z = selection_rows(z)
            n = len(z["window_times_s"])
            values, context = _components(z, path, manifest, representations, paired)
        if n < 4:
            raise ValueError("Choose at least four observations for a descriptive comparison.")
        # Dense Gram matrices and distance ranks should fit in one local process.
        if 8 * n * n * (3 * len(representations) + 6) > 2**30:
            raise ValueError("Pairwise geometry exceeds 1 GiB of working arrays. Select fewer observations or components.")
        spaces = {name: _geometry(values, name.split("+"), n) for name in representations}
        pairs = []
        for left, right in combinations(spaces, 2):
            a, x, u = spaces[left]
            b, y, v = spaces[right]
            pairs.append(dict(left=left, right=right, linear_cka=float(np.vdot(a, b)),
                              debiased_linear_cka=None if u is None or v is None else float(np.vdot(u, v)),
                              rsa_spearman=None if x is None or y is None else float(x @ y)))
            if measurements.issuperset(left.split("+") + right.split("+")):
                pairs[-1]["scope"] = "Paired measurements only. This comparison uses no token or normalization features."
        return dict(status="ok", source_path=str(path), n_observations=n, pairs=pairs, **context,
                    paired_sources={key: str(value) for key, value in paired.items()},
                    missing_cells={k: int(np.isnan(values[k]).sum()) for k in sorted(requested) if k not in STAGES},
                    method="Linear CKA, U-centered linear CKA (may be negative, null for degenerate kernels) "
                           "and Spearman RSA on squared Euclidean distances. "
                           "Distances are ranked at 1e-12 of the maximum. RSA is null if all distances tie. "
                           "Mean token vectors or categorical ID frequencies. Other columns are standardized with "
                           "missing cells filled at the mean. Components have equal total variance.",
                    scope="Descriptive across all supplied rows, including any held-out rows. Use debiased_linear_cka for high dimensions. Shared "
                          "features and repeated observations can inflate similarity. Confirm on independent data.")
