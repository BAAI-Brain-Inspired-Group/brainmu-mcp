"""Reusable observation rows in a readout NPZ. Values precede all fold-specific transforms."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import sparse

COHORT_SCALING = "relative_variance_v1"


def signature(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def split_signature(splits):
    return signature(*(a for split in splits for a in split))


def save_blocks(arrays, features, prefix=""):
    """Store each measured component once. Invalid sensor values remain NaN."""
    inventory = {}
    blocks = dict(features)
    joint_parts = {"side_info": ("window_mean", "window_log_scale"),
                   "segment_stats": ("segment_mean", "segment_log_scale")}
    for joint, (mean, log) in joint_parts.items():
        if joint in blocks or (mean in blocks and log in blocks):
            if joint not in blocks:
                blocks[joint] = np.column_stack((blocks[mean], blocks[log]))
            blocks.pop(mean, None)
            blocks.pop(log, None)
    for name, x in blocks.items():
        key = prefix + "X_" + name
        if name in {"ids_indices", "ids_data", "ids_indptr"}:
            raise ValueError(f"Reserved sparse array name {name}. Rename this predictor.")
        info = dict(shape=list(x.shape), key=key)
        if sparse.issparse(x):
            x = x.tocsr()
            for attr in ("data", "indices", "indptr"):
                arrays[key + "_" + attr] = getattr(x, attr)
            info["format"] = "csr"
        else:
            arrays[key] = x
            info["format"] = "dense"
        inventory[name] = info
        for i, part in enumerate(joint_parts.get(name, ())):
            inventory[part] = dict(format="half", key=key, half=i, shape=[x.shape[0], x.shape[1] // 2])
    return inventory


def save_rows(arrays, splits, observation_ids):
    """Use one row order for outcomes, predictors, splits and predictions."""
    ids = np.asarray(observation_ids, str)
    if len(np.unique(ids)) != len(ids) or np.any(np.char.strip(ids) == ""):
        raise ValueError("Readouts need distinct nonempty observation IDs.")
    arrays["observation_id"] = ids
    fold = np.full(len(ids), -1, dtype=int)
    for i, (train, test) in enumerate(splits):
        arrays[f"train_rows_{i}"] = train
        arrays[f"test_rows_{i}"] = test
        fold[test] = i
    arrays.setdefault("fold", fold)  # Preserve user-supplied fold IDs.


def save_features(arrays, report, windows, splits, engine, *, aggregation=None):
    """Preserve actual training membership, including exclusions and train-only rows."""
    ids = arrays["observation_id"]
    fold_ids = [int(arrays["fold"][test[0]]) for _, test in splits]
    info = dict(engine=engine, windows=windows, n_folds=len(splits), fold_ids=fold_ids,
                alpha=report.get("alpha", 1.0),
                aggregation=aggregation or report["aggregation"], rows_sha256=signature(ids),
                folds_sha256=split_signature(splits),
                rows="X rows and outcomes follow observation_id. train_rows_i and test_rows_i index these rows. "
                     "NaN marks invalid measurements. Fit preprocessing on train rows only.")
    if engine == "cohort":
        info["scaling"] = COHORT_SCALING
    # A file carries its own evidence for reusing a prediction. Older files can still supply X.
    keys = [key for key in arrays if key.startswith("X_") or "_X_" in key]
    keys.extend(row["prediction_key"] for row in prediction_rows(report))
    checks = {key: signature(arrays[key]) for key in keys}
    arrays["feature_info_json"] = np.array(json.dumps(dict(info, ridge_v1=checks), allow_nan=False))
    report.update(reusable_features=info, folds_sha256=info["folds_sha256"], rows_sha256=info["rows_sha256"])
    report["continue_with"] = ("Pass features_npz_path alone to compare_neural_representations to inspect this file. "
                               "Add representations to reuse matching predictions and fit new combinations.")


def prediction_rows(report):
    """Expose the same expression and prediction key for both readout entry points."""
    if "scores" in report:
        yield from report["scores"]
    else:
        for window, result in report["windows"].items():
            for name, value in result["scores"].items():
                row = dict(window=window, representation="+".join(report["components"][name]), layout="cohort",
                           prediction_key=result["prediction_keys"][name], balanced_accuracy=value)
                summary = result.get("subject_summary") or {}
                people = summary.get("scores", {}).get(name, {}).get("by_subject")
                if people:
                    row["by_subject"] = people
                elif result["aggregation"] == "mean_subject_BA":
                    row["by_subject"] = {f["subject_id"]: f["scores"][name] for f in result["folds"]}
                yield row


def observation_context(report):
    """Keep the origin of the observations when a comparison moves to another file."""
    fields = ("dataset", "subjects", "unit", "time_reference", "token_selection", "selection", "clock_source",
              "selection_npz_path", "normalization_scope", "normalization_notice", "n_partial_windows",
              "incomplete_windows", "coverage_notice")
    context = {key: report[key] for key in fields if key in report}
    if "settings" in report:
        settings = report["settings"]
        context["selection"] = {k: settings[k] for k in ("event_type", "subject_label", "classes", "windows_s",
                                "time_mode", "scheme", "test_split", "train_split") if settings.get(k) is not None}
    return context


def inspect_readout(z, path):
    """Describe saved scores and available components without loading the feature matrices."""
    if "readout_json" not in z:
        raise ValueError("Supply a prediction NPZ from a brainµ readout.")
    report = json.loads(z["readout_json"].item())
    fields = report.get("reusable_features", {}).get("windows", {})
    windows = report.get("windows") or {report.get("feature_window", "mean"): report}
    first = next(iter(windows.values()))
    n = first["n_observations"] if "n_observations" in first else len(z["fold"])
    result = dict(status="ok", source=str(path), n_observations=n, n_test=first["n_test"],
                  metric="balanced_accuracy" if "windows" in report else report["metric"],
                  aggregation=report["aggregation"], prediction_kind=report["prediction_kind"],
                  prediction_alignment=report["prediction_alignment"],
                  cv=report.get("cv") or dict(scheme=report["settings"]["scheme"], n_folds=len(first["folds"])),
                  windows={key: list(fields.get(key, {})) for key in windows},
                  scores=[dict(row, prediction_source="saved") for row in prediction_rows(report)])
    result.update(task_type="classification" if "labels" in z or "windows" in report else "regression",
                  alpha=report.get("alpha", 1.0))
    result.update(observation_context(report))
    for key in ("outcome", "classes", "baseline", "method", "classifier", "feature_window",
                "comparison_scope", "combination", "regression_reference", "layout_notice"):
        if key in report:
            result[key] = report[key]
    if baseline := report.get("settings", {}).get("baseline"):
        result["baseline"] = "+".join(report["components"][baseline])
    if "source" in report:
        result["input_path"] = report["source"]
    if fields:
        result["features_npz_path"] = str(path)
    return result


def load_features(z, window, requested):
    if "feature_info_json" not in z:
        raise ValueError("No saved feature rows. Run the original readout with export_features=true.")
    info = json.loads(z["feature_info_json"].item())
    windows = info["windows"]
    if window is None and len(windows) == 1:
        window = next(iter(windows))
    if window not in windows:
        raise ValueError(f"Select feature_window from {list(windows)}.")
    fields = windows[window]
    ids = z["observation_id"]
    n = len(ids)
    if ids.shape != (n,) or signature(ids) != info["rows_sha256"]:
        raise ValueError("Saved observation IDs or their order changed.")
    splits = [(z[f"train_rows_{i}"], z[f"test_rows_{i}"]) for i in range(info["n_folds"])]
    if not splits or split_signature(splits) != info["folds_sha256"]:
        raise ValueError("Saved training or test membership changed.")
    fold = np.full(n, -1, dtype=int)
    for fid, (_, test) in zip(info["fold_ids"], splits):
        fold[test] = fid
    if "fold" in z and not np.array_equal(z["fold"], fold):
        raise ValueError("Saved fold IDs disagree with test membership.")
    features = {}
    checks = info.get("ridge_v1", {})
    verified = set()
    for name in requested.intersection(fields):
        field = fields[name]
        key = field["key"]
        keys = [key + "_" + k for k in ("data", "indices", "indptr")] if field["format"] == "csr" else [key]
        for item in keys:
            if checks and item not in verified and checks.get(item) != signature(z[item]):
                raise ValueError(f"Saved feature values changed for {name}.")
            verified.add(item)
        if field["format"] == "csr":
            x = sparse.csr_matrix(tuple(z[k] for k in keys), shape=tuple(field["shape"]))
            x.check_format(full_check=True)
        elif field["format"] == "half":
            x = np.hsplit(z[key], 2)[field["half"]]
        else:
            x = z[key]
        if x.ndim != 2 or x.shape[0] != n or list(x.shape) != field["shape"]:
            raise ValueError(f"Invalid saved feature shape for {name}.")
        features[name] = x
    return info, window, ids, splits, fold, features


def paired_values(table, ids, field):
    """Only explicit one-to-one IDs may attach a new measurement to saved rows."""
    if set(table) != {field, "observation_id"}:
        raise ValueError(f"Expected exactly observation_id and {field}. Found {list(table)[:8]}. "
                         "The saved readout supplies the folds and matches IDs in any order.")
    keys = table["observation_id"].astype(str)
    values = table[field]
    if keys.shape != ids.shape or values.shape[:1] != ids.shape or set(keys) != set(ids):
        raise ValueError("Match every observation_id exactly once.")
    lookup = dict(zip(keys, range(len(keys))))
    return values[[lookup[k] for k in ids]]


def differences(scores, baseline):
    """Signed changes in reported metrics, always on the same test observations."""
    out = {}
    if baseline is not None:
        if baseline not in scores:
            raise ValueError("Include the baseline expression in representations.")
        for name, value in scores.items():
            if name != baseline:
                out[name] = (value - scores[baseline] if value is not None and scores[baseline] is not None else None)
    return out
