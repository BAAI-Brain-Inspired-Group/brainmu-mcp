"""Align targets, paired measurements and encoding contexts for a common readout."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..array_io import open_npz
from ..representations.alignment import intervals, left_edge
from ..representations.bundle import bundle_file, resampling_bounds, window_side_summary
from ..representations.normalization import POOLING, SEGMENT_FEATURES, WINDOW_FEATURES, context_features, context_rows
from .features import paired_values
from .window_cv import TIME_TOL, _purge, check_alignment


def aligned_rows(table, bundle, manifest, keys):
    """Match subsets by unique ID or physical interval. Check every supplied key."""
    times = bundle["window_times_s"]
    n = len(times)
    take = slice(None)
    count = n
    subset = manifest.get("selection") or manifest.get("selection_npz_path")
    if "trial_id" in table:
        labels = table["trial_id"]
        count = len(labels) if labels.ndim == 1 else 0
        if not count or labels.dtype.kind not in "iuU" or "window_trial_id" not in bundle:
            raise ValueError("Supply one integer or string trial_id per window with IDs in the bundle.")
        labels = labels.astype(str)
        wanted = bundle["window_trial_id"].astype(str)
        if (wanted.shape != (n,) or len(np.unique(wanted)) != n or len(np.unique(labels)) != count
                or not np.all(np.char.strip(labels) != "")):
            raise ValueError("Use one window per trial with unique nonempty trial_id values.")
        if subset and count > n:
            by_id = dict(zip(labels, range(count)))
            take = np.array([by_id.get(name, -1) for name in wanted])
            if (take < 0).any():
                raise ValueError("Missing selected trial_id in paired table.")
        if not np.array_equal(labels[take], wanted):
            raise ValueError("trial_id must match the bundle in window order.")
    elif "window_times_s" not in table or manifest.get("clock_source") == "trial_order":
        raise ValueError("Include matching trial_id or physical window_times_s in the target NPZ.")
    if "window_times_s" in table:
        other = table["window_times_s"]
        if subset and "trial_id" not in table and other.ndim == 2 and len(other) > n:
            if manifest.get("clock_source", "unknown") == "unknown":
                raise ValueError("A time subset requires a known physical clock or trial_id.")
            count = len(other)
            from scipy.spatial import cKDTree

            # A match requires both endpoints within tolerance and no second candidate.
            distance, indices = cKDTree(intervals(other)).query(times, k=2, p=np.inf)
            take = indices[:, 0]
            if (np.any(distance[:, 0] > TIME_TOL) or np.any(distance[:, 1] <= TIME_TOL)
                    or len(np.unique(take)) != n):
                raise ValueError("Match each selected window_times_s interval exactly once or use trial_id.")
        if other.shape != (count, 2):
            raise ValueError("Expected one window_times_s pair per input row.")
        check_alignment(times, other[take])
    result = {}
    for name in (*keys, "trial_id"):
        if name in table:
            if table[name].shape[:1] != (count,):
                raise ValueError(f"Expected {count} rows for {name}.")
            result[name] = table[name][take]
    return result


def paired_predictors(paired, bundle, manifest, *, recording_ids=None):
    """Use the same numeric measurement file for a readout, association or trajectory."""
    result = {}
    for name, filename in paired.items():
        source = Path(filename).expanduser().resolve()
        try:
            with open_npz(source) as table:
                if "observation_id" in table or "window_times_s" not in bundle:
                    if "observation_id" not in bundle:
                        raise ValueError("Use trial_id or window_times_s for a bundle or selection.")
                    x = paired_values(table, bundle["observation_id"], "targets")
                else:
                    fields = aligned_rows(table, bundle, manifest, ("targets", "recording_ids"))
                    if "recording_ids" in fields and (recording_ids is None or not np.array_equal(
                            fields["recording_ids"], recording_ids)):
                        raise ValueError("Match recording_ids to the reference rows.")
                    times = bundle["window_times_s"]
                    if ("trial_id" not in fields and "recording_ids" not in fields
                            and len(np.unique(times, axis=0)) != len(times)):
                        raise ValueError("Repeated clocks require trial_id or matching recording_ids.")
                    x = fields.get("targets")
                if (x is None or x.ndim not in (1, 2) or not x.size or x.dtype.kind not in "iuf"
                        or not np.isfinite(x).all()):
                    raise ValueError("Expected finite numeric targets [rows, features]. Check empty windows.")
                result[name] = x.astype(float).reshape(len(x), -1)
        except ValueError as exc:
            raise ValueError(f"paired_npz_paths[{name!r}] ({source.name}): {exc}") from exc
    return result


def saved_rows(z):
    """Expose the source keys retained by a single-bundle readout."""
    rows = {"observation_id": z["observation_id"]}
    if "window_times_s" in z:
        rows["window_times_s"] = z["window_times_s"]
        if "trial_id" in z:
            rows["window_trial_id"] = z["trial_id"]
    return rows


def _purge_context(cv, rows, times, records):
    """Token overlap alone misses different time patches of the same encoded segment."""
    times = intervals(times, "encoding context times")
    if rows.shape != (len(cv.times), len(times)):
        raise ValueError("Encoding contexts do not match the observation rows.")
    for i, (train, test) in enumerate(cv.splits):
        held = np.zeros(rows.shape[1], bool)
        held[rows[test].indices] = True
        remove = (rows @ held) > 0
        # Query intervals can be disjoint while the original encodings overlap.
        for record in records:
            if not (on_test := np.intersect1d(record, test)).size:
                continue
            touched = np.unique(rows[on_test].indices)
            touched = touched[np.argsort(times[touched, 0])]
            other = np.unique(rows[record].indices)
            safe = _purge(times, other, touched, cv.summary["gap_s"])
            overlaps = np.ones(len(times), bool)
            overlaps[safe] = False
            remove[record] |= (rows[record] @ overlaps) > 0
        keep = train[~remove[train]]
        if len(keep) < 2:
            raise ValueError(f"Fold {i + 1} has fewer than two training rows after excluding shared "
                             "encoding contexts. Use separate recordings or blocks.")
        cv.splits[i] = (keep, test)
        details = cv.summary["folds"][i]
        excluded = len(train) - len(keep)
        details.update(train=len(keep), shared_context_purged=details.get("shared_context_purged", 0) + excluded)
        details["purged"] += excluded


def _contexts(z, manifest, offsets, cv, *, pooled=False):
    """Map observations to their original encoding intervals before fitting a fold."""
    from scipy.sparse import eye

    source = resampling_bounds(z, manifest)
    records = cv.records if cv is not None and manifest.get("clock_source") != "trial_order" else []
    if "segment_indices_flat" in z:
        times = z["segment_times_s"]
        rows = context_rows(z["segment_indices_flat"], offsets, len(times))
    elif manifest.get("selection"):
        times = z["source_times_s"]
        rows = context_rows(z["source_indices"], offsets, len(times))
    elif source is not None or pooled:
        times = z["window_times_s"]
        rows = eye(len(times), format="csr")
    else:
        return None
    if cv is None:
        return rows
    if source is not None:
        # Resampling saw one continuous input before recording IDs were attached.
        # Assigning new IDs cannot undo shared source samples.
        times, records = source, [np.arange(len(cv.times))]
    if pooled:
        # Use exactly the target midpoints pooled into each neural window by pool_samples.
        centers = z["window_times_s"].mean(axis=1)
        order = np.argsort(centers, kind="stable")
        edges = np.searchsorted(centers[order], left_edge(cv.times))
        members = np.concatenate([order[a:b] for a, b in edges])
        offsets = np.r_[0, np.cumsum(edges[:, 1] - edges[:, 0])]
        rows = context_rows(members, offsets, len(centers)) @ rows
    _purge_context(cv, rows, times, records)
    return rows


def normalization(z, manifest, requested, offsets, cv):
    """Purge shared contexts for every comparison, even when only codes were requested."""
    archive = "segment_indices_flat" in z
    selected = manifest.get("selection")
    if requested.intersection(SEGMENT_FEATURES) and requested.intersection(WINDOW_FEATURES):
        raise ValueError("Choose normalization statistics for the supplied data source.")
    stats = requested.intersection((*SEGMENT_FEATURES, *WINDOW_FEATURES))
    rows = _contexts(z, manifest, offsets, cv)
    context = {}
    for key in ("n_partial_windows", "incomplete_windows"):
        if manifest.get(key):
            context[key] = manifest[key]
            context["coverage_notice"] = "Includes partial source windows. Check window_partial or window_incomplete."
    if manifest.get("normalization_scope") == "whole_run":
        context.update(normalization_scope="whole_run",
                       normalization_notice="Training and test windows share whole-run normalization.")
    if not stats:
        return {}, context
    if stats.intersection(SEGMENT_FEATURES):
        if not archive or "segment_mean" not in z:
            raise ValueError("Segment readouts need archived segment_stats. Include them in the selection.")
        values = context_features(rows, z["segment_mean"], z["segment_scale"], z["segment_channel_valid"],
                                  archive=True)
        sizes = np.diff(rows.indptr)
        return values, {**context, "segment_stats": dict(scope="full source segments", pooling=POOLING,
                        segments_per_observation=[int(sizes.min()), int(sizes.max())],
                        segment_log_scale="log1p(segment_scale)", joint=["segment_mean", "segment_log_scale"])}
    if selected:
        if "window_mean" not in z:
            raise ValueError("Include side_info in the native selection to read window statistics.")
        means, logs = z["window_mean"], z["window_log_scale"]
        valid = z.get("window_row_valid", np.isfinite(means) & np.isfinite(logs))
        values = context_features(rows, means, logs, valid, archive=False)
    else:
        side = window_side_summary(z, manifest).astype(np.float64)
        if "window_row_valid" in z:
            valid = z["window_row_valid"].reshape(len(side), -1)
            side[~np.tile(valid, (1, 2))] = np.nan
        means, logs = np.split(side, 2, axis=1)
        values = dict(side_info=side, window_mean=means, window_log_scale=logs)
    return values, {**context, "side_info": dict(scope="whole encoding window", pooling=POOLING,
                    features=[s for s in WINDOW_FEATURES[1:] if s in stats or "side_info" in stats],
                    window_log_scale="log1p(abs(window_scale))",
                    validity="window_row_valid" if "window_row_valid" in z else "saved values")}


def purge_bundle_context(root, manifest, cv, *, pooled=False):
    """Apply the same source exclusions to pre-pooled features."""
    if pooled or manifest.get("n_segments") or manifest.get("encoding_context"):
        with open_npz(bundle_file(root, manifest, "tokens_and_side.npz")) as z:
            _contexts(z, manifest, z.get("window_token_offsets"), cv, pooled=pooled)
