"""Compare linear readouts of fixed sensor grids using common held-out windows."""
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import roc_auc_score

from ..array_io import open_npz
from ..representations.alignment import save_result
from ..representations.bundle import bundle_file, read_manifest
from ..representations.normalization import SEGMENT_FEATURES, WINDOW_FEATURES, check_expressions
from ..representations.selection import selection_rows
from .feature_kernels import (
    STAGES,
    centered_kernel,
    feature_gram,
    id_gram,
    linear_gram,
    pooled_features,
    side_kernel,
    stage_values,
    token_ranges,
)
from .features import (
    COHORT_SCALING,
    inspect_readout,
    load_features,
    observation_context,
    paired_values,
    prediction_rows,
    save_blocks,
    save_features,
    save_rows,
    signature,
    split_signature,
)
from .observations import aligned_rows, normalization, paired_predictors, saved_rows
from .window_cv import make_window_cv

# Names specify retained axes, not axes to reduce.
LAYOUTS = {"grid": (), "space": (2,), "time": (1,), "mean": (1, 2)}


class _VariableGrid(ValueError):
    """A valid set of observations may lack a common patch layout."""


def grid_shape(z):
    """Validate a common space-major, time-minor grid, including block boundaries."""
    rows = z["block_token_offsets"]
    coords = z["coordinates_flat"]
    if (rows.ndim != 2 or rows.shape[1] < 2 or len(rows) == 0 or rows.dtype.kind not in "iu"
            or rows[0, 0] != 0 or rows[-1, -1] != len(coords)
            or not np.array_equal(rows[1:, 0], rows[:-1, -1])
            or coords.shape != (len(coords), 2) or coords.dtype.kind not in "iu"):
        raise ValueError("Expected sensor bundles with contiguous block offsets and [space, time] coordinates.")
    n = len(rows)
    rows = rows.astype(np.int64, copy=False)
    if "window_token_offsets" in z and not np.array_equal(z["window_token_offsets"], np.r_[rows[:, 0], rows[-1, -1]]):
        raise ValueError("Block and window offsets disagree.")
    counts = np.diff(rows, axis=1)
    if np.any(counts <= 0):
        raise ValueError("All windows must have the same nonempty blocks.")
    if not np.all(counts == counts[0]):
        raise _VariableGrid("All windows must have the same nonempty blocks. Try layouts=['mean'].")
    cells = coords.reshape(n, -1, 2)
    if not np.all(cells == cells[0]):
        raise _VariableGrid("Patch positions differ across windows. Check coverage or use layouts=['mean'].")
    t = len(np.unique(cells[0, :, 1]))
    if np.any(counts[0] % t):
        raise ValueError("Expected a rectangular sensor grid in every block.")
    grid = cells[0].reshape(-1, t, 2)
    boundaries = rows[0] // t
    sensor_rows = grid[:, 0, 0].astype(np.int64)
    if (not np.all(grid[:, :, 1] == np.arange(t)) or not np.all(grid[:, :, 0] == grid[:, :1, 0])
            or any(np.any(np.diff(sensor_rows[a:b]) <= 0) for a, b in zip(boundaries, boundaries[1:]))):
        raise ValueError("Expected distinct sensor rows and ordered time bins in each block.")
    return n, len(grid), t


def _models(stages, layouts, token_gram, summaries, saved=()):
    """Share each token kernel within a layout and release it after its last use."""
    from collections import Counter

    plans = [(name, name.split("+")) for name in stages]
    for layout in layouts:
        remaining = Counter(s for name, parts in plans if name not in saved for s in parts if s in STAGES)
        cache = {}
        for name, parts in plans:
            tokens = [s for s in parts if s in STAGES]
            if not tokens and layout != layouts[0]:
                continue
            if name in saved:
                yield name, layout if tokens else "window", (), ()
                continue
            grams = []
            for stage in tokens:
                if stage not in cache:
                    cache[stage] = token_gram(stage, layout)
                grams.append(cache[stage])
                remaining[stage] -= 1
                if not remaining[stage]:
                    del cache[stage]
            side = tuple(summaries[s] for s in parts if s not in STAGES)
            yield name, layout if tokens else "window", tuple(grams), side


def kernels(root, manifest, z, shape, stages, layouts, offsets, summaries, export=None):
    dims = (int(offsets[-1]),) if offsets is not None else shape

    def token_gram(stage, layout):
        x = stage_values(root, manifest, z, dims, stage)
        if layout == "mean":
            bounds = offsets if offsets is not None else np.arange(len(x) + 1) * np.prod(x.shape[1:3])
            values = pooled_features(x.reshape(-1, x.shape[-1]), bounds, stage == "ids")
            if export is not None:
                export[stage] = values
            return feature_gram(values)
        axes = LAYOUTS[layout]
        if stage == "ids":
            return id_gram(x, axes)
        return linear_gram(x.mean(axis=axes, dtype=np.float64) if axes else x)

    return _models(stages, layouts, token_gram, summaries)


def ridge(kernel, train, test, y, weights, alpha=1.0, *, side=None):
    """Fit ridge on concatenated blocks with unit total training variance per block."""
    components = kernel if isinstance(kernel, tuple) else (kernel,)
    k = None
    count = 0
    for component in components:
        block = centered_kernel(component, train, weights)
        if block is not None:
            k = block if k is None else k + block
            count += 1
    for values in (side if isinstance(side, tuple) else (() if side is None else (side,))):
        block = side_kernel(values, train, weights)
        if block is not None:
            block /= np.diag(block[train]) @ weights
            k = block if k is None else k + block
            count += 1
    intercept = weights @ y
    if k is None:
        return np.broadcast_to(intercept, (len(test),) + y.shape[1:])
    k /= count
    a = k[train]
    a.flat[::len(train) + 1] += alpha / (len(train) * weights)
    return intercept + k[test] @ solve(a, y - intercept, assume_a="pos")


def readout(kernel, y, splits, classification, alpha=1.0, *, side=None):
    """Return the pooled held-out metric and per-window decision scores."""
    if classification:
        levels, indices = np.unique(y, return_inverse=True)
        target = np.eye(len(levels))[indices.ravel()]
    else:
        target = y.astype(float)
    predictions = np.full(target.shape, np.nan)
    for train, test in splits:
        if classification:
            counts = target[train].sum(axis=0)
            if np.any(counts == 0):
                raise ValueError("Every class must occur in each training fold.")
            weights = 1 / (len(levels) * counts[indices[train]])
        else:
            weights = np.full(len(train), 1 / len(train))
        predictions[test] = ridge(kernel, train, test, target[train], weights, alpha, side=side)
    return _bundle_score(target, predictions, splits, classification), predictions


def _class_recall(observed, winners):
    """Give each tied winner an equal share of the credit in the observed class."""
    hits = winners / winners.sum(axis=1, keepdims=True) * observed
    return hits.sum(axis=0) / observed.sum(axis=0)


def _bundle_score(target, predictions, splits, classification):
    test = np.concatenate([te for _, te in splits])
    p, observed = predictions[test], target[test]
    if classification:
        if not np.all(observed.sum(axis=0)):
            raise ValueError("Balanced accuracy needs every class in the combined test set.")
        winners = np.isclose(p, p.max(axis=1, keepdims=True), atol=1e-12, rtol=0)
        score = np.mean(_class_recall(observed, winners))
    else:
        score = np.corrcoef(p, observed)[0, 1] if np.ptp(p) and np.ptp(observed) else None
    return score


def _diagnostics(y, predictions, splits, classes):
    if classes is None:
        # Each reference prediction must use the same purged training rows as the fitted model.
        y = np.asarray(y, dtype=float)
        ref_sse = sum(np.square(y[te] - y[tr].mean()).sum() for tr, te in splits)
        rs = [np.corrcoef(y[te], predictions[te])[0, 1] for _, te in splits
              if len(te) >= 3 and np.ptp(y[te]) and np.ptp(predictions[te])]
        held = np.concatenate([te for _, te in splits])
        sse = np.square(y[held] - predictions[held]).sum()
        return {"r2_vs_train_mean": float(1 - sse / ref_sse) if ref_sse > 0 else None,
                "mean_fold_r": float(np.mean(rs)) if rs else None, "r_folds": len(rs),
                "mae": float(np.mean(np.abs(y[held] - predictions[held]))),
                "constant_target_folds": sum(int(not np.ptp(y[te])) for _, te in splits)}
    held = np.concatenate([te for _, te in splits])
    p = predictions[held]
    winners = np.isclose(p, p.max(axis=1, keepdims=True), atol=1e-12, rtol=0)
    ties = winners.sum(axis=1) > 1
    counts = winners[~ties].sum(axis=0)
    recall = _class_recall(y[held, None] == classes, winners)
    result = {"predicted_counts": counts.tolist(), "ties": int(ties.sum()), "recall_by_class": recall.tolist()}
    if np.count_nonzero(counts) < 2:
        result["warning"] = "Fewer than two distinct predictions. Check the decision scores and class balance."
    if len(classes) == 2:
        positive = y == classes[1]
        auc = [roc_auc_score(positive[te], predictions[te, 1]) for _, te in splits
               if np.unique(positive[te]).size == 2]
        result.update(mean_fold_auc=float(np.mean(auc)) if auc else None, auc_folds=len(auc))
    return result


def _predictor_sources(sources, outcome):
    """Check selected predictors before fitting, including those already in a saved readout."""
    target = Path(outcome).expanduser().resolve() if outcome else None
    paths = {}
    for name, filename in sources.items():
        path = Path(filename).expanduser().resolve()
        # Saved measurements may outlive their original files.
        if target and (path == target or (path.exists() and target.exists() and path.samefile(target))):
            raise ValueError(f"Use separate files for predictors and outcomes. Predictor {name!r} uses the outcome file.")
        paths[name] = str(path)
    return paths


def compare_neural_representations(
    bundle_dir=None, targets_npz_path=None, task_type=None, *, representations=None, layouts=None,
    alpha=None, output_npz_path=None, selection_npz_path=None, paired_npz_paths=None,
    export_features=False, features_npz_path=None, feature_window=None, baseline=None, gap_s=0.,
):
    if sum(bool(v) for v in (selection_npz_path, bundle_dir, features_npz_path)) != 1:
        raise ValueError("Choose one input: bundle_dir, selection_npz_path or features_npz_path.")
    if export_features and not output_npz_path:
        raise ValueError("Set output_npz_path to save reusable features.")
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("Use a finite positive ridge alpha.")
    if features_npz_path:
        if gap_s:
            raise ValueError("Saved splits are fixed. Set gap_s on the source bundle or selection.")
        if layouts is not None:
            raise ValueError("Saved features already have a layout. Omit layouts.")
        source = Path(features_npz_path).expanduser().resolve()
        with open_npz(source) as z:
            if representations is None and not any((targets_npz_path, task_type, paired_npz_paths, baseline,
                                                    alpha, feature_window, output_npz_path, export_features)):
                return inspect_readout(z, source)
            return _reuse(z, source, feature_window, representations, targets_npz_path,
                          task_type, paired_npz_paths or {}, alpha, baseline, output_npz_path, export_features)
    if feature_window is not None:
        raise ValueError("feature_window requires features_npz_path.")
    if task_type not in ("classification", "regression") or not targets_npz_path:
        raise ValueError("Specify classification or regression and a targets_npz_path.")
    if export_features and layouts is not None and "mean" not in layouts:
        raise ValueError("Include the mean layout to export reusable observation features.")
    alpha = 1. if alpha is None else alpha
    if layouts is not None and (not layouts or len(layouts) != len(set(layouts)) or not set(layouts).issubset(LAYOUTS)):
        raise ValueError(f"Choose layouts from {', '.join(LAYOUTS)}. Omit layouts for window statistics.")
    classification = task_type == "classification"
    arrays = {}
    with ExitStack() as stack:
        root = None
        if selection_npz_path:
            selection = stack.enter_context(open_npz(Path(selection_npz_path).expanduser()))
            manifest, z = selection_rows(selection)
            if layouts and layouts != ["mean"]:
                raise ValueError("Selections support layouts=['mean']. Use the full bundle for fixed grids.")
        else:
            root = Path(bundle_dir).expanduser().resolve()
            manifest = read_manifest(root)
            z = stack.enter_context(open_npz(bundle_file(root, manifest, "tokens_and_side.npz")))
        if layouts is None and (export_features or selection_npz_path or manifest.get("bundle_type") == "brainrosetta_tokens_v1"):
            layouts = ["mean"]
        if representations is None:
            saved = set(manifest.get("representations_saved", []))
            if "codevec_flat.npy" in manifest.get("files", []):
                saved.add("codevec")
            representations = [s for s in STAGES if s in saved or s == "ids"]
        paired = paired_npz_paths or {}
        builtin = (*STAGES, *WINDOW_FEATURES, *SEGMENT_FEATURES)
        if any(not k.isidentifier() or k in builtin for k in paired):
            raise ValueError("Use distinct, non-reserved identifiers for paired_npz_paths.")
        requested = check_expressions(representations, (*builtin, *paired))
        if set(paired) - requested:
            raise ValueError("Include each paired_npz_paths name in representations.")
        times = z["window_times_s"]
        n = len(times)
        if manifest.get("n_windows", n) != n:
            raise ValueError("Manifest and bundle window counts differ.")
        path = Path(targets_npz_path).expanduser().resolve()
        with open_npz(path) as table:
            targets = aligned_rows(table, z, manifest, ("labels", "targets", "groups", "recording_ids", "fold"))
        if "window_trial_id" in z:
            arrays["trial_id"] = z["window_trial_id"].astype(str)
        key = "labels" if classification else "targets"
        if key not in targets:
            raise ValueError(f"Supply {key} in the target NPZ for {task_type}.")
        y = targets[key]
        if not classification and y.shape == (n, 1):
            # align_to_neural_windows retains the feature axis for a single stream.
            y = y[:, 0]
        _validate_target(y, n, classification, arrays)
        if gap_s and manifest.get("clock_source", "unknown") in ("trial_order", "unknown"):
            raise ValueError("gap_s requires a physical recording clock.")
        cv = make_window_cv(times, targets.get("groups"), targets.get("recording_ids"), fold=targets.get("fold"),
                            independent_trials="trial_id" in targets, gap_s=gap_s)
        if manifest.get("clock_source") == "trial_order":
            cv.summary["median_stride_s"] = None
        total = len(z["coordinates_flat"])
        if manifest.get("total_tokens", total) != total:
            raise ValueError("Manifest and coordinate counts differ.")
        offsets = shape = None
        fallback = None
        if "block_token_offsets" not in z and layouts is None and "window_token_offsets" in z:
            layouts = ["mean"]
            fallback = "No fixed sensor grid. Using mean pooling across observed tokens."
        if layouts != ["mean"] or "window_token_offsets" not in z:
            try:
                shape = grid_shape(z)
            except _VariableGrid as exc:
                if layouts is not None or "window_token_offsets" not in z:
                    raise
                layouts = ["mean"]
                fallback = f"{exc} Using mean pooling across observed tokens."
            if shape is not None and shape[0] != n:
                raise ValueError("Grid and target window counts differ.")
        if shape is None:
            offsets = token_ranges(z)
        if layouts is None:
            # A singleton axis makes averaging it and retaining it identical.
            layouts = ["mean", "space", "time", "grid"] if min(shape[1:]) > 1 else ["mean", "grid"]
            if shape[1:] == (1, 1):
                layouts = ["grid"]
        arrays[key] = y
        arrays.update(window_times_s=times, fold=np.full(n, -1, dtype=int))
        for i, (_, test) in enumerate(cv.splits):
            arrays["fold"][test] = i
        for field in ("fold", "recording_ids", "groups"):
            if field in targets:
                arrays[field] = targets[field]
        ranges = offsets if offsets is not None else np.arange(n + 1) * (shape[1] * shape[2])
        summaries, details = normalization(z, manifest, requested, ranges, cv)
        if paired:
            details["paired_sources"] = _predictor_sources(paired, path)
            summaries.update(paired_predictors(paired, z, manifest, recording_ids=targets.get("recording_ids")))
            details["paired_features"] = {k: summaries[k].shape[1] for k in paired}
        export = {name: x for name, x in summaries.items() if name in requested} if export_features else None
        models = kernels(root, manifest, z, shape, representations, layouts, offsets, summaries, export)
        result = _score(models, y, cv.splits, cv.summary, classification, alpha, arrays, output_npz_path, baseline)
        result.update(details, engine="bundle")
        if fallback:
            result["layout_notice"] = fallback
        if selection_npz_path:
            result["selection_npz_path"] = str(Path(selection_npz_path).expanduser().resolve())
        result["entry"] = manifest.get("entry")
        result["clock_source"] = manifest.get("clock_source")
        if shape is not None:
            result.update(grid_shape=list(shape), grid_axes=["window", "sensor_patch", "time_patch"])
        else:
            counts = np.diff(offsets)
            result.update(tokens_per_window={"min": int(counts.min()), "max": int(counts.max())},
                          pooling="Each observed token contributes equally within its window. Check sensor coverage.")
        if output_npz_path:
            ids = arrays.get("trial_id")
            if ids is None or len(np.unique(ids)) != n:
                ids = [f"{i}@{a:.17g},{b:.17g}" for i, (a, b) in enumerate(times)]
            if manifest.get("session_id"):
                sid = manifest["session_id"]
                arrays["session_id"] = np.full(n, sid)
                ids = [f"{sid}/{trial}" for trial in ids]
            if "channel_names" in z:
                arrays["channel_names"] = z["channel_names"]
            if "row_labels" in manifest:
                arrays["row_labels"] = np.asarray(manifest["row_labels"])
            save_rows(arrays, cv.splits, ids)
            if export_features:
                save_features(arrays, result, {"mean": save_blocks(arrays, export)}, cv.splits, "bundle")
        result["source"] = str(Path(selection_npz_path or bundle_dir).resolve())
        result["outcome"] = str(path)
        return _save(result, arrays, cv.splits, output_npz_path)


def _validate_target(y, n, classification, arrays):
    if (y.shape != (n,) or y.dtype.kind not in ("iufbU" if classification else "iuf")
            or (y.dtype.kind == "f" and not np.isfinite(y).all()) or np.unique(y).size < 2):
        raise ValueError("Supply a nonconstant target vector with one valid target per window.")
    if classification:
        arrays["classes"], counts = np.unique(y, return_counts=True)
        if np.min(counts) < 2:
            raise ValueError("Each class needs training and test examples. For continuous targets use regression.")


def _score(models, y, splits, summary, classification, alpha, arrays, output_path, baseline, *,
           cohort=None, aggregation="pooled", saved=None):
    """Use the original estimator and aggregation for both fresh and saved rows."""
    from sklearn.metrics import balanced_accuracy_score

    metric = "balanced_accuracy" if classification else "r2_vs_train_mean"
    held = np.concatenate([te for _, te in splits])
    scores = []
    if not classification:
        aggregation = "pooled"
    if cohort is not None:
        from .cohort import predict_cohort, subject_rows, subject_scores

        people = subject_rows(arrays["subject_id"], y, held) if classification else {}
    for stage, layout, grams, side in models:
        pred = saved.get(stage) if saved else None
        row = dict(representation=stage, layout=layout, prediction_key=f"{stage}_{layout}",
                   prediction_source="saved" if pred is not None else "fit")
        if cohort is None:
            if pred is None:
                value, pred = readout(grams, y, splits, classification, alpha, side=side)
            else:
                target = (y[:, None] == arrays["classes"]) if classification else y.astype(float)
                value = _bundle_score(target, pred, splits, classification)
        else:
            parts = stage.split("+")
            if classification and any(len(np.unique(y[rows])) != len(arrays["classes"])
                                      for rows in [held, *(tr for tr, _ in splits)]):
                raise ValueError("Each training fold and the pooled test rows must contain all classes.")
            if pred is None:
                pred = predict_cohort(cohort, parts, splits, y, classification=classification, alpha=alpha)
            if classification:
                per_person = subject_scores(y, pred, people)
                if aggregation == "mean_subject_BA":
                    if len(per_person) != len(splits):
                        raise ValueError("Each held-out person must have all classes for mean_subject_BA.")
                    for fold, (_, te) in zip(summary["folds"], splits):
                        fold["subject_id"] = str(arrays["subject_id"][te[0]])
                        fold.setdefault("scores", {})[stage] = round(per_person[fold["subject_id"]], 6)
                    value = np.mean(list(per_person.values()))
                else:
                    value = balanced_accuracy_score(y[held], pred[held])
                    row["by_subject"] = {k: round(v, 6) for k, v in per_person.items()}
                value = round(float(value), 6)
            else:
                value = (np.corrcoef(y[held], pred[held])[0, 1]
                         if np.ptp(y[held]) and np.ptp(pred[held]) else None)
        row["balanced_accuracy" if classification else "pearson_r"] = value
        if cohort is None or not classification:
            row.update(_diagnostics(y, pred, splits, arrays.get("classes")))
        scores.append(row)
        if output_path:
            arrays[row["prediction_key"]] = pred
    kind = ("class_label" if cohort is not None else "decision_scores") if classification else "scalar"
    result = dict(status="ok", metric=metric, alpha=alpha, scores=scores, cv=summary, n_test=len(held),
                  prediction_kind=kind, aggregation=aggregation, folds_sha256=split_signature(splits),
                  prediction_alignment="Features, outcomes and predictions follow observation_id. Score only fold >= 0. "
                                       "Use train_rows_i and test_rows_i for fold positions starting at 0. "
                                       "For cohort sources, source_observation_row points to each observation.",
                  target_sha256=signature(y))
    result["method"] = ("Ridge on training-standardized columns with balanced class weights for classification."
                        if cohort is not None else
                        "Ridge on centered token blocks and standardized auxiliary columns. "
                        "Classification uses one-hot targets and equal total weight per class.")
    if not classification:
        result["regression_reference"] = (
            "r2_vs_train_mean = 1 - pooled test SSE / SSE of each fold's training mean. "
            "Negative means worse than that baseline. Pooled Pearson r can reflect differences between fold means.")
    if len(scores) > 1:
        result["comparison_scope"] = "Exploratory comparisons on the same splits. Confirm selected effects on fresh data."
    if any("+" in row["representation"] for row in scores):
        result["combination"] = ("Nonconstant components share one unit of total training variance equally. "
                                 "Adding a component changes regularization. Score gains alone do not establish unique information.")
    if classification:
        result.update(classes=arrays["classes"].tolist(), test_counts=np.unique(y[held], return_counts=True)[1].tolist())
    if baseline is not None:
        refs = {r["layout"]: r for r in scores if r["representation"] == baseline}
        if not refs:
            raise ValueError("Include the baseline expression in representations.")
        result["baseline"] = baseline
        for row in scores:
            ref = refs.get(row["layout"], refs.get("window"))
            if ref is None:
                if len(refs) > 1:
                    raise ValueError("Choose one layout for a token baseline compared with window statistics.")
                ref = next(iter(refs.values()))
            row["minus_baseline"] = {k: row[k] - ref[k] for k in dict.fromkeys((metric, "pearson_r", "mae", "mean_fold_r"))
                                     if row.get(k) is not None and ref.get(k) is not None}
    return result


def _save(result, arrays, splits, output_path):
    if output_path:
        arrays["fold_train"] = np.zeros((len(splits), len(arrays["fold"])), dtype=bool)
        for i, (train, _) in enumerate(splits):
            arrays["fold_train"][i, train] = True
        if "reusable_features" in result:
            result["features_npz_path"] = str(Path(output_path).expanduser().resolve())
        arrays["readout_json"] = np.array(json.dumps(result, allow_nan=False))
        result["output_npz_path"] = save_result(output_path, **arrays)
    return result


def _saved_predictions(z, report, info, window, names, alpha, y):
    """Only the supplied file can contribute predictions. Never search other runs."""
    checks = info.get("ridge_v1")
    if not checks or alpha != info["alpha"]:
        return {}
    if info["engine"] == "cohort" and info.get("scaling") != COHORT_SCALING:
        return {}  # Older fits could discard varying columns in small physical units.
    if (report["target_sha256"] != signature(y) or report["engine"] != info["engine"]
            or report["alpha"] != alpha or dict(report["reusable_features"], ridge_v1=checks) != info):
        return {}
    saved = {}
    for row in prediction_rows(report):
        name = row["representation"]
        if (name not in names or row.get("window", report.get("feature_window", "mean")) != window
                or row["layout"] not in ("mean", "window", "cohort")):
            continue
        key = row["prediction_key"]
        if checks.get(key) != signature(z[key]):
            raise ValueError(f"Saved predictions changed for {name}.")
        saved[name] = z[key]
    return saved


def _reuse(z, path, window, names, target, task, paired, alpha, baseline, output, export):
    if not names:
        raise ValueError("Specify representations to compare on the saved rows.")
    if baseline is not None and baseline not in names:
        names = [baseline, *names]
    requested = set().union(*(name.split("+") for name in names))
    info, window, ids, splits, fold, features = load_features(z, window, requested)
    if any(not k.isidentifier() or k in info["windows"][window] or k in (*STAGES, *SEGMENT_FEATURES, *WINDOW_FEATURES)
           for k in paired) or set(paired) - requested:
        raise ValueError("Use new predictor names and include each in representations.")
    check_expressions(names, (*info["windows"][window], *paired))
    original_task = "classification" if "labels" in z else "regression"
    task = task or original_task
    if task not in ("classification", "regression") or (not target and task != original_task):
        raise ValueError("Supply a new targets_npz_path when changing the task type.")
    classification = task == "classification"
    key = "labels" if classification else "targets"
    y = z[key] if not target else _attached(target, ids, key, "targets_npz_path")
    arrays = {k: z[k] for k in ("trial_id", "subject_id", "session_id", "split", "window_times_s",
                                  "recording_ids", "groups", "channel_names", "channel_units", "row_labels") if k in z}
    if output and info["engine"] == "cohort":
        prefix = f"w{list(info['windows']).index(window)}_"
        for k in z:
            if k.startswith(("source_", prefix + "source_")) and k != "source_prediction_row":
                arrays[k.removeprefix(prefix)] = z[k]
    _validate_target(y, len(ids), classification, arrays)
    arrays.update(observation_id=ids, fold=fold)
    arrays[key] = y
    report = json.loads(z["readout_json"].item())
    outcome = str(Path(target).expanduser().resolve()) if target else report.get("outcome")
    sources = {k: v for k, v in report.get("paired_sources", {}).items() if k in features}
    attached = _predictor_sources({**sources, **paired}, outcome)
    features.update(paired_predictors(paired, saved_rows(z), report, recording_ids=z.get("recording_ids")))
    summary = dict(scheme="saved", folds=[dict(fold_id=fid, train=len(tr), test=len(te))
                   for fid, (tr, te) in zip(info["fold_ids"], splits)])
    cohort = info["engine"] == "cohort"
    alpha = info["alpha"] if alpha is None else alpha
    saved = {} if task != original_task else _saved_predictions(z, report, info, window, names, alpha, y)
    if "gap_s" in report.get("cv", {}):
        summary["gap_s"] = report["cv"]["gap_s"]
    if cohort:
        models = ((name, "cohort", None, None) for name in names)
    else:
        models = _models(names, ["mean"], lambda name, layout: feature_gram(features[name]), features, saved)
    result = _score(models, y, splits, summary, classification, alpha, arrays, output, baseline,
                    cohort=features if cohort else None, aggregation=info["aggregation"], saved=saved)
    result.update(observation_context(report), source=str(path), feature_window=window, engine=info["engine"],
                  outcome=outcome or "saved", rows_sha256=info["rows_sha256"])
    if attached:
        result["paired_features"] = {k: features[k].shape[1] for k in attached}
        result["paired_sources"] = attached
    if output:
        save_rows(arrays, splits, ids)
    if export:
        save_features(arrays, result, {window: save_blocks(arrays, features)}, splits, info["engine"],
                      aggregation=info["aggregation"])
    return _save(result, arrays, splits, output)


def _attached(path, ids, key, argument):
    try:
        with open_npz(Path(path).expanduser()) as table:
            return paired_values(table, ids, key)
    except ValueError as exc:
        raise ValueError(f"{argument} ({Path(path).name}): {exc}") from exc
