"""Compare token representations on the same observations and held-out sessions."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..brainrosetta.archive import Session, _manifest, iter_windows, local_session_ids, lookup
from ..representations.normalization import POOLING, SEGMENT_FEATURES, check_expressions, context_features, context_rows
from .features import differences, save_blocks, save_features, save_rows, signature, split_signature

_FEATURES = {
    "codevec": "Mean quantized code vector (codevec) across tokens.",
    "ids": "Categorical token ID histogram within each codebook, normalized to sum to one.",
    "segment_mean": "Per-channel means from the encoding segments.",
    "segment_scale": "Per-channel raw scales from the encoding segments.",
    "segment_log_scale": "Per-channel log1p scales from the encoding segments.",
    "segment_stats": "Segment means and log1p scales together in one block.",
    "spatial": "Mean codevec per position patch.",
    "spatiotemporal": "Mean codevec per position patch and time bin.",
    "bandpower": "Log Welch power per reference channel in bands with edges 1, 4, 8, 13, 30, 45 Hz.",
    "temporal": "Ten centered time-bin means per auxiliary control channel.",
}


class Cohort(BaseModel):
    """Classification on a local v1 dataset. Select event values or one label per subject."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    scheme: Literal["original", "within_subject", "cross_subject", "subject", "session"] = Field(
        description="subject/session regroup rows into up to five folds. With test_split, original fits one pooled "
                    "model. within_subject trains on each person's own rows, cross_subject on other people's rows. "
                    "Both fit once per test person and average their balanced accuracies."
    )
    test_split: str | None = None
    train_split: str = "train"
    event_type: str | None = None
    subject_label: str | None = None
    classes: list[str] | None = None
    session_ids: list[str] | None = Field(
        default=None, description="Defaults to the entire catalog. For a subset, choose from local_session_ids."
    )
    modality: str | None = None
    windows_s: dict[str, tuple[float, float]] | None = Field(
        default=None, description="Named [start, end) seconds from the event start in each sample. Omit for full events."
    )
    time_mode: Literal["center", "contained"] = Field(
        default="center", description="Keep tokens by center time or require full token coverage inside the window."
    )
    time_bins: int | None = Field(default=None, ge=1)
    control_dir: str | None = None
    export_features: bool = Field(default=False, description=(
        "Add pre-fit component matrices to predictions.npz for external analysis or "
        "compare_neural_representations(features_npz_path=...)."
    ))
    baseline: str | None = Field(default=None, description="An expression in this comparison. Report score minus baseline.")
    representations: list[str] | None = Field(
        default=None, description=(
            "Compare expressions on matched rows. Join components with '+'. Choose ids (per-book frequencies), "
            "codevec (mean), spatial, spatiotemporal (time_bins > 1), segment_mean, segment_scale, "
            "segment_log_scale, segment_stats (means and log1p scales), bandpower or temporal. "
            "Omit for mean and frequency plus requested grids and signal controls."
        ),
    )

    def comparisons(self, raw_dir):
        if self.representations is None:
            # Keep historical score and prediction keys for callers using the defaults.
            names = {"mean": ("codevec",), "frequency": ("ids",)}
            if self.time_bins:
                names["spatial"] = ("spatial",)
                if self.time_bins > 1:
                    names["spatiotemporal"] = ("spatiotemporal",)
            if raw_dir:
                names["bandpower"] = ("bandpower",)
            if self.control_dir:
                names["temporal"] = ("temporal",)
            return names
        requested = check_expressions(self.representations, _FEATURES)
        if "spatiotemporal" in requested and (self.time_bins or 1) < 2:
            raise ValueError("Set cohort.time_bins > 1 for spatiotemporal features.")
        if "bandpower" in requested and not raw_dir:
            raise ValueError("Bandpower requires clean_npz_path with one <session_id>.npz per session.")
        if "temporal" in requested and not self.control_dir:
            raise ValueError("Temporal controls require cohort.control_dir with one <session_id>.npz per session.")
        return {name: tuple(name.split("+")) for name in self.representations}

    def check(self):
        if not self.event_type and not self.subject_label:
            raise ValueError("Specify event_type for event labels or subject_label for one outcome per person.")
        if self.subject_label and self.scheme not in ("original", "subject"):
            raise ValueError("Use original or subject for subject-level labels.")
        if self.scheme in ("subject", "session"):
            if self.test_split is not None or self.train_split != "train":
                raise ValueError("Group folds replace the original split. Omit train_split and test_split.")
        elif not self.test_split or not self.train_split or self.test_split == self.train_split:
            raise ValueError("Choose distinct train_split and test_split names from the dataset.")
        if self.classes is not None and (len(set(self.classes)) < 2 or len(set(self.classes)) != len(self.classes)):
            raise ValueError("Choose at least two distinct class values.")
        if self.windows_s is not None:
            if not self.event_type or not self.windows_s:
                raise ValueError("windows_s requires event_type and named [start, end] pairs.")
            for name, (start, end) in self.windows_s.items():
                if not name.strip() or start >= end:
                    raise ValueError(f"Window {name!r} needs a nonempty name and start < end.")


def _subject_label(session, field):
    subject = session.subject
    if subject.get("ID") is None or not str(subject["ID"]).strip():
        raise ValueError("Subject.ID is required for a subject label.")
    label = subject.get(field)
    if (not isinstance(label, (str, int, float)) or not str(label).strip()
            or isinstance(label, float) and not np.isfinite(label)):
        raise ValueError(f"Expected a subject label in Subject.{field}.")
    return str(label)


def _record_times(times, w):
    """Retain clocks for every source row, including those averaged into a subject."""
    origin = float(w.sample.info.get("start_time_seconds", np.nan))
    times["sample_start_s"].append(origin)
    if w.event_index is not None:
        event = w.sample.events[w.event_index]
        base = origin if np.isfinite(origin) else 0.
        end = event.get("end_time")
        times["event_bounds_s"].append((base + float(event["start_time"]),
                                        base + float(end) if end is not None else np.nan))
    times["window_bounds_s"].append(w.bounds_s)
    times["token_bounds_s"].append((w.times[:, 0].min(), w.times[:, 1].max()))
    context = w.context_bounds_s
    times["context_bounds_s"].append(context if context is not None else (np.nan, np.nan))


def _features(session, cfg, span, raw_dir, counts, times, requested):
    """One pass over this recording. Label, clock and QC filters apply to every feature."""
    from scipy import sparse

    from .paired import paired_features

    sid = session.row["session_id"]
    subject = session.row["subject_id"]
    person_label = _subject_label(session, cfg.subject_label) if cfg.subject_label else None
    controls = requested.intersection({"bandpower", "temporal"})
    fields = {name: [] for name in _FEATURES if name in requested and name not in controls}
    stats = requested.intersection(SEGMENT_FEATURES)
    grid = requested.intersection({"spatial", "spatiotemporal"})
    bins = cfg.time_bins or 1
    rows, bounds, bad = [], [], []
    skipped = {}
    for w in iter_windows(session, event_type=cfg.event_type, event_window_s=span,
                          time_mode=cfg.time_mode, counts=skipped):
        info = w.sample.info
        split = info["split"]
        if cfg.test_split and split not in (cfg.train_split, cfg.test_split):
            counts["other_split"] += 1
            continue
        label = person_label or w.event_label
        if cfg.classes is not None and label not in cfg.classes:
            counts["other_class"] += 1
            continue
        if controls and "start_time_seconds" not in info:
            raise ValueError("Raw comparisons require a recording clock on every sample.")
        if span is not None and w.incomplete:
            counts["incomplete_window"] += 1
            continue
        if grid:
            if bins * session.spatial[0] > len(w.ids):
                counts["missing_cells"] += 1
                continue
            sums, size = w.grid_totals(session, bins)
            if not size.all():
                counts["missing_cells"] += 1
                continue
            if "spatial" in grid:
                fields["spatial"].append((sums.sum(axis=1) / size.sum(axis=1)).ravel())
            if "spatiotemporal" in grid:
                fields["spatiotemporal"].append((sums / size).ravel())
        if "codevec" in fields:
            mean = (sums.sum(axis=(0, 1)) / len(w.ids) if grid
                    else lookup(session.book, w.ids).mean(axis=0, dtype=np.float64))
            fields["codevec"].append(mean)
        if "ids" in fields:
            fields["ids"].append(sparse.csr_matrix(w.code_frequencies().reshape(1, -1)))
        if stats:
            seg = w.sample.segments
            if seg is None:
                raise ValueError(f"No segment_stats in {sid}. Select sessions with statistics or omit segment features.")
            indices = np.searchsorted(seg.token_stops, w.coords[:, 1], side="right")
            touched = context_rows(indices, [0, len(indices)], len(seg.mean))
            summary = context_features(touched, seg.mean, seg.scale, np.broadcast_to(seg.valid, seg.mean.shape),
                                       archive=True)
            for name in stats:
                fields[name].append(summary[name][0])
        rows.append((subject, sid, split, w.trial_id, label))
        _record_times(times, w)
        bounds.append(w.bounds_s)
        bad.append(info.get("sample_bad_channels", {}).get(session.modality, []))
    counts.update(skipped)
    if not rows:
        return [], {}
    x = {k: sparse.vstack(v, format="csr") if k == "ids" else np.stack(v) for k, v in fields.items()}
    for directory, mode in ((raw_dir, "bandpower"), (cfg.control_dir, "temporal")):
        if mode in controls:
            path = Path(directory).expanduser() / (sid + ".npz")
            if not path.is_file():
                raise ValueError(f"Missing {mode} control for {sid}. Supply {path} or omit {mode}.")
            x[mode] = paired_features(path, session, np.asarray(bounds), bad, mode=mode)
    return rows, x


def _collect(root, ids, cfg, span, raw_dir, requested):
    from scipy import sparse

    counts, rows, parts = Counter(), [], []
    totals, windows, times = {}, [], defaultdict(list)
    layout = None
    sensors = requested.intersection((*SEGMENT_FEATURES, "spatial", "spatiotemporal", "bandpower"))
    for sid in ids:
        session = Session(root, sid, cfg.modality)
        if sensors and session.static is not None:
            raise ValueError("Segment statistics, spatial grouping and bandpower require sensor recordings.")
        records, x = _features(session, cfg, span, raw_dir, counts, times, requested)
        if not records:
            continue
        signature = [session.entry]
        if sensors:
            signature.extend([session.spatial, session.patch,
                              [(c["channel_name"], c["row"], c["slot"], c.get("physical_unit"))
                               for c in session.channels]])
        if "temporal" in requested:
            with np.load(Path(cfg.control_dir).expanduser() / (sid + ".npz"), allow_pickle=False) as z:
                signature.append(z["channel_names"].tolist())
        if layout is not None and layout != signature:
            raise ValueError(f"Modality or channel layout differs in {sid}. Match feature columns before pooling.")
        layout = signature
        windows.extend(records)
        if not cfg.subject_label:
            rows.extend(records)
            parts.append(x)
            continue
        # Keep one sum per subject across all sessions, never a cohort-wide window matrix.
        person, _, split, _, label = records[0]
        original, sums, sizes = totals.setdefault(person, ((split, label), defaultdict(int), defaultdict(int)))
        if label != original[1] or (cfg.test_split and any(r[2] != original[0] for r in records)):
            raise ValueError(f"Conflicting labels or source splits for subject {person}.")
        for name, arr in x.items():
            if name in SEGMENT_FEATURES:
                sums[name] += np.nansum(arr, axis=0)
                sizes[name] += np.isfinite(arr).sum(axis=0)
            else:
                if sparse.issparse(arr):
                    sums[name] += sparse.csr_matrix(np.ones((1, len(records)))) @ arr
                else:
                    sums[name] += arr.sum(axis=0, dtype=float)
                sizes[name] += len(records)
    for person, ((split, label), sums, sizes) in totals.items():
        for name in sizes.keys() & set(SEGMENT_FEATURES):
            sizes[name] = np.where(sizes[name] > 0, sizes[name], np.nan)
        parts.append({k: v / sizes[k] for k, v in sums.items()})
        rows.append((person, person, split if cfg.test_split else "", person, label))
    if not rows:
        raise ValueError(f"No matching observations. Skipped {dict(counts)}. "
                         "Inspect event times, quality flags and split names for the selected sessions.")
    values = {}
    for name in parts[0]:
        stack = sparse.vstack if name == "ids" else np.vstack
        values[name] = stack([p[name] for p in parts])
    return (np.array(rows, dtype=str), values, windows, dict(counts), layout[0],
            {key: np.asarray(v, dtype=float) for key, v in times.items()}, layout)


def _design(features, components, train, test):
    """Fit imputation and column scales on training rows, with equal variance per component."""
    from scipy import sparse
    from sklearn.preprocessing import StandardScaler

    fit, held = [], []
    for name in components:
        x = features[name]
        a, b = x[train], x[test]
        if name in SEGMENT_FEATURES:
            count = np.isfinite(a).sum(axis=0)
            mean = np.nansum(a, axis=0) / np.maximum(count, 1)
            a = np.where(np.isfinite(a), a, mean)
            b = np.where(np.isfinite(b), b, mean)
        scale = StandardScaler(with_mean=False).fit(a)
        # Compare training spread with rounding error in the same units as each column.
        keep = np.sqrt(scale.var_) > len(train) * np.finfo(float).eps * np.abs(scale.mean_)
        if not keep.any():
            raise ValueError(f"No varying training features for {name} in this fold.")
        weight = np.sqrt(keep.sum() * len(components))
        fit.append(scale.transform(a)[:, keep] / weight)
        held.append(scale.transform(b)[:, keep] / weight)

    def join(blocks):
        if len(blocks) == 1:
            return blocks[0]
        if any(sparse.issparse(x) for x in blocks):
            return sparse.hstack(blocks, format="csr")
        return np.column_stack(blocks)

    return join(fit), join(held)


def _folds(data, cfg):
    from .window_cv import cohort_splits

    subjects, sessions, split, _, y = data.T
    classes = set(y)
    if len(classes) < 2 or (cfg.classes and classes != set(cfg.classes)):
        raise ValueError("Expected at least two classes and all requested labels in the selected observations.")
    return cohort_splits(subjects, sessions, split, scheme=cfg.scheme, train_split=cfg.train_split,
                         test_split=cfg.test_split, labels=y if cfg.subject_label and cfg.scheme == "subject" else None)


def predict_cohort(features, components, folds, y, *, classification=True, alpha=1.):
    """Write held-out predictions in observation order on first use and reuse."""
    from sklearn.linear_model import Ridge, RidgeClassifier

    if classification and y.dtype.kind == "U":
        predictions = np.full_like(y, "")
    elif classification and y.dtype.kind in "iu" and (y.max() > 2**53 or y.min() < -(2**53)):
        # Keep large integer class IDs lossless. Only test rows contain predictions.
        predictions = np.full_like(y, np.iinfo(y.dtype).max)
    else:
        predictions = np.full(len(y), np.nan)
    for i, (tr, te) in enumerate(folds):
        try:
            fit, held_out = _design(features, components, tr, te)
            options = dict(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=200)
            model = RidgeClassifier(class_weight="balanced", **options) if classification else Ridge(**options)
            predictions[te] = model.fit(fit, y[tr]).predict(held_out)
        except ValueError as exc:
            raise ValueError(f"Could not fit feature {'+'.join(components)!r} in fold {i}. {exc}") from exc
    return predictions


def subject_rows(subjects, y, held):
    """Balanced accuracy per person requires all outcome classes for that person."""
    groups = defaultdict(list)
    for row in held:
        groups[str(subjects[row])].append(row)
    classes = set(y)
    return {person: rows for person, rows in groups.items() if set(y[rows]) == classes}


def subject_scores(y, pred, people):
    from sklearn.metrics import balanced_accuracy_score

    return {person: float(balanced_accuracy_score(y[rows], pred[rows])) for person, rows in people.items()}


def _evaluate(data, features, cfg, folds, comparisons):
    from sklearn.metrics import balanced_accuracy_score

    subjects, _, _, _, y = data.T
    classes = set(y)
    individual = cfg.scheme in ("within_subject", "cross_subject")
    held = np.concatenate([te for _, te in folds])
    if set(y[held]) != classes:
        raise ValueError("Test set is missing one or more classes.")
    summary = []
    for train, test in folds:
        if set(y[train]) != classes or (individual and set(y[test]) != classes):
            raise ValueError("A training fold or a per-subject test is missing a class. Check labels and splits.")
        summary.append(dict(train=len(train), test=len(test), train_subjects=len(set(subjects[train])),
                            test_subjects=len(set(subjects[test])),
                            shared_subjects=len(set(subjects[train]) & set(subjects[test]))))
    output = {}
    scores = {}
    per_subject = {}
    eligible = {} if cfg.subject_label else subject_rows(subjects, y, held)
    if not cfg.subject_label:
        per_subject = dict(complete_class_coverage=len(eligible), total=len(set(subjects[held])), scores={})
    for name, components in comparisons.items():
        pred = output["pred_" + name] = predict_cohort(features, components, folds, y)
        by_subject = subject_scores(y, pred, eligible)
        if individual:
            score = np.mean(list(by_subject.values()))
            for details, (_, test) in zip(summary, folds):
                details["subject_id"] = str(subjects[test[0]])
                details.setdefault("scores", {})[name] = round(by_subject[details["subject_id"]], 6)
        else:
            score = balanced_accuracy_score(y[held], pred[held])
        scores[name] = round(float(score), 6)
        if per_subject and eligible:
            values = list(by_subject.values())
            per_subject["scores"][name] = dict(mean=round(float(np.mean(values)), 6),
                                               min=round(float(min(values)), 6), max=round(float(max(values)), 6))
            if not individual:
                per_subject["scores"][name]["by_subject"] = {k: round(v, 6) for k, v in by_subject.items()}
    return dict(scores=scores, subject_summary=per_subject or None, folds=summary, n_test=len(held),
                test_class_counts=dict(Counter(y[held].tolist())),
                aggregation="mean_subject_BA" if individual else "pooled_BA"), output


def _timing(times):
    """Compare the requested end with both the selected tokens and their encoding context."""
    from .window_cv import TIME_TOL

    start, end = times["window_bounds_s"].T
    context_end = times["context_bounds_s"][:, 1]
    known = np.isfinite(context_end)
    duration = end - start
    summary = dict(
        duration_s=dict(min=float(duration.min()), median=float(np.median(duration)), max=float(duration.max())),
        token_ends_after_window=int(np.sum(times["token_bounds_s"][:, 1] > end + TIME_TOL)),
        context_known=int(known.sum()),
        context_ends_after_window=int(np.sum(context_end > end + TIME_TOL)) if known.any() else None,
        max_context_overrun_s=float(np.max(context_end[known] - end[known], initial=0.)) if known.any() else None,
    )
    if "event_bounds_s" in times:
        event_end = times["event_bounds_s"][:, 1]
        summary["event_end_known"] = int(np.isfinite(event_end).sum())
        summary["window_ends_after_event"] = (int(np.sum(end > event_end + TIME_TOL))
                                               if summary["event_end_known"] else None)
    return summary


def _source_rows(windows, times, data, cfg):
    """Map source events to the observations shared by all windows."""
    keys = ("subject_id", "session_id", "split", "trial_id", "labels")
    source = {"source_" + k: np.asarray(col) for k, col in zip(keys, zip(*windows))}
    source["source_sample_start_s"] = times["sample_start_s"]
    if cfg.event_type:
        source["source_event_bounds_s"] = times["event_bounds_s"]
    # A person-level prediction can pool many windows from several sessions.
    if cfg.subject_label:
        by_subject = {s: i for i, s in enumerate(data[:, 0])}
        obs = np.array([by_subject[s] for s in source["source_subject_id"]])
    else:
        obs = np.arange(len(windows))
    source["source_observation_row"] = obs
    return source


def _validation(dataset, cfg, result, source, folds):
    """Identify matched observations separately from the assignment of sessions to folds."""
    digest = hashlib.sha256(json.dumps([dataset, cfg.event_type, cfg.subject_label]).encode())
    for key, values in source.items():
        array = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
        digest.update(json.dumps([key, array.shape, array.dtype.str]).encode())
        digest.update(array)
    # Sessions stay intact in these splits. Keep session hashes comparable with earlier reports.
    _, first = np.unique(source["source_session_id"], return_index=True)
    rows = source["source_observation_row"][first]
    train, test = (np.stack([np.isin(rows, f[i]) for f in folds]) for i in (0, 1))
    assignments = hashlib.sha256(digest.digest())
    assignments.update(train)
    assignments.update(test)
    methods = {
        "original": "Named archive splits",
        "within_subject": "Named splits, same subject training sessions for each test subject",
        "cross_subject": "Named splits, other subjects' training sessions for each test subject",
        "subject": "StratifiedKFold on subject rows (seed 33)" if cfg.subject_label else "GroupKFold by subject",
        "session": "GroupKFold by session",
    }
    sizes = [fold["test_subjects"] for fold in result["folds"]]
    aggregation = ("Mean of per-subject balanced accuracies" if result["aggregation"] == "mean_subject_BA"
                   else "Balanced accuracy across all held-out rows pooled together")
    return dict(method=methods[cfg.scheme], fold_count=len(sizes),
                test_subjects_per_fold=sizes if len(sizes) <= 10 else dict(min=min(sizes), max=max(sizes)),
                subjects_disjoint_in_every_fold=all(f["shared_subjects"] == 0 for f in result["folds"]),
                sessions_disjoint_in_every_fold=not (train & test).any(),
                score_aggregation=aggregation, observations_sha256=digest.hexdigest(),
                folds_sha256=assignments.hexdigest())


def evaluate_cohort(dataset_dir, cohort, output_dir, raw_dir=None):
    """Matched classification on v1 sessions. Named time controls keep the exact same observations."""
    cfg = Cohort.model_validate(cohort)
    cfg.check()
    comparisons = cfg.comparisons(raw_dir)
    if cfg.baseline is not None and cfg.baseline not in comparisons:
        raise ValueError("Include the baseline expression in representations.")
    requested = set().union(*comparisons.values())
    root = Path(dataset_dir).expanduser().resolve()
    doc = _manifest(root)
    ids = [r["session_id"] for r in doc["sessions"]]
    if cfg.session_ids is not None:
        selected = set(cfg.session_ids)
        if not selected or len(selected) != len(cfg.session_ids) or selected - set(ids):
            raise ValueError("Provide distinct session_ids from the catalog.")
        ids = [i for i in ids if i in selected]
    missing = set(ids) - set(local_session_ids(root, doc))
    if missing:
        raise ValueError(f"Missing local metadata or shards for {len(missing)} of {len(ids)} sessions "
                         f"(including {min(missing)}). Download them or pass selected local_session_ids from "
                         "inspect_brainrosetta_dataset as cohort.session_ids.")
    dest = Path(output_dir).expanduser().resolve()
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty output directory for the cohort evaluation.")
    report = dict(status="ok", engine="cohort", alpha=1., dataset=doc["dataset_name"], settings=cfg.model_dump(),
                  weights_sha256=doc["tokenizer"]["weights_sha256"],
                  features={k: " ".join(_FEATURES[name] for name in v) for k, v in comparisons.items()},
                  signal_bandpower_computed="bandpower" in requested,
                  metric="Balanced Accuracy", classifier="Balanced ridge, alpha=1, training-fold column scaling, "
                  "equal total variance per component",
                  unit="subject" if cfg.subject_label else "event", sessions=len(ids), windows={})
    if requested.intersection(SEGMENT_FEATURES):
        report["segment_pooling"] = (
            POOLING + (" Subject averages ignore invalid channels per window." if cfg.subject_label else "")
            + " Missing values use training-fold means. Constant training columns are omitted."
        )
    predictions, reference, exported = {}, None, {}
    for i, (name, span) in enumerate((cfg.windows_s or {"event": None}).items()):
        try:
            data, features, windows, skipped, entry, times, layout = _collect(root, ids, cfg, span, raw_dir, requested)
            if reference is None:
                reference = windows
                folds = _folds(data, cfg)
            elif (reference != windows or entry != report["tokenizer_entry"]
                  or any(not np.array_equal(predictions["source_" + k], times[k], equal_nan=True)
                         for k in ("sample_start_s", "event_bounds_s") if k in times)):
                raise ValueError(f"Different observations from the first window ({len(windows)} vs {len(reference)}). "
                                 f"Choose intervals with identical coverage. Skipped {skipped}.")
            result, preds = _evaluate(data, features, cfg, folds, comparisons)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise ValueError(f"Window {name!r} ({span or 'full span'}) failed. {exc}") from exc
        if i == 0:
            source = _source_rows(windows, times, data, cfg)
            report.update(tokenizer_entry=entry,
                          validation=_validation(doc["dataset_name"], cfg, result, source, folds),
                          recording_clock_windows=int(np.isfinite(times["sample_start_s"]).sum()),
                          time_reference=("Windows start at offsets from the event onset in each sample. "
                                          "Default spans use the full event, which may be a fragment of a longer block."
                                          if cfg.event_type else "Full archive sample."),
                          token_selection=("Token center inside window" if cfg.time_mode == "center"
                                           else "Entire token inside window"),
                          sampling_unit=("Average of all eligible windows per subject" if cfg.subject_label
                                         else "One row per matching event occurrence within a sample"),
                          prediction_alignment="Features, labels and predictions follow observation_id in all windows. "
                                               "Score only rows with fold >= 0. train_rows_i and test_rows_i index "
                                               "observations in fold i. source_observation_row maps each source "
                                               "to its observation. Source bounds use recording "
                                               "time when source_sample_start_s is known, else sample time. "
                                               "context_bounds_s covers encoding segments (NaN if unavailable).")
            predictions.update(source)
        if cfg.export_features:
            exported[name] = save_blocks(predictions, features, f"w{i}_")
            if i == 0 and len(layout) >= 4:
                predictions["channel_names"] = np.asarray([row[0] for row in layout[3]], str)
                predictions["channel_units"] = np.asarray([row[3] or "" for row in layout[3]], str)
        del features
        result["prediction_keys"] = {key: f"w{i}_pred_{key}" for key in comparisons}
        if cfg.baseline is not None:
            result["score_minus_baseline"] = differences(result["scores"], cfg.baseline)
        report["windows"][name] = dict(n_windows=len(windows), n_observations=len(data), skipped=skipped,
                                      prediction_prefix=f"w{i}_", timing=_timing(times), **result)
        predictions.update({f"w{i}_{key}": a for key, a in preds.items()})
        for key in ("window_bounds_s", "token_bounds_s", "context_bounds_s"):
            predictions[f"w{i}_source_{key}"] = times[key]
    report["included_sessions"] = len({row[1] for row in reference})
    report["subjects"] = len({row[0] for row in reference})
    report.update(prediction_kind="class_label", aggregation=result["aggregation"],
                  target_sha256=signature(data[:, 4]), folds_sha256=split_signature(folds),
                  components={k: list(v) for k, v in comparisons.items()})
    subject, session, split, trial, labels = data.T
    predictions.update(subject_id=subject, split=split, labels=labels)
    if not cfg.subject_label:
        predictions.update(session_id=session, trial_id=trial)
    ids = subject if cfg.subject_label else [f"{s}/{t}" for s, t in zip(session, trial)]
    save_rows(predictions, folds, ids)
    if exported:
        save_features(predictions, report, exported, folds, "cohort")
        report["features_npz_path"] = str(dest / "predictions.npz")
    dest.mkdir(parents=True, exist_ok=True)
    report["predictions_path"] = str(dest / "predictions.npz")
    path = dest / "multivariable_decoding_report.json"
    report["report_path"] = str(path)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    predictions["readout_json"] = np.array(payload)
    created = []
    try:
        with (dest / "predictions.npz").open("xb") as f:
            created.append(dest / "predictions.npz")
            np.savez_compressed(f, **predictions)
        with path.open("x", encoding="utf-8") as f:
            created.append(path)
            f.write(payload)
    except BaseException:
        for file in created:
            file.unlink(missing_ok=True)
        raise
    return report
