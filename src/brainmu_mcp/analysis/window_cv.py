"""Recording times and cohort boundaries for probe and multi-target cross-validation."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

# Compare seconds with an absolute tolerance, even for Unix timestamps.
TIME_TOL = 1e-6


def check_alignment(times: np.ndarray, target_times: np.ndarray) -> None:
    other = np.asarray(target_times, dtype=np.float64)
    if other.shape != times.shape:
        raise ValueError(f"Expected target window_times_s shape {times.shape}, got {other.shape}.")
    mismatch = ~np.isclose(times, other, atol=TIME_TOL, rtol=0)
    if mismatch.any():
        i = int(np.flatnonzero(mismatch.any(axis=1))[0])
        raise ValueError(f"Target window_times_s mismatch at row {i}. Align targets to the bundle windows.")


def match_target_rows(root, manifest, times, targets) -> str:
    """Verify every supplied row key. Synthetic trial order is not a physical timestamp."""
    from ..representations.bundle import bundle_file

    matched = []
    if "window_times_s" in targets:
        check_alignment(times, targets["window_times_s"])
        if manifest.get("clock_source") != "trial_order":
            matched.append("timestamps")
    if "trial_id" in targets:
        with np.load(bundle_file(root, manifest, "tokens_and_side.npz"), allow_pickle=False) as z:
            ids = targets["trial_id"]
            if "window_trial_id" in z:
                if (ids.shape != (len(times),) or ids.dtype.kind not in "iuU"
                        or not np.array_equal(ids.astype(str), z["window_trial_id"].astype(str))
                        or np.any(np.char.strip(ids.astype(str)) == "")
                        or (not matched and len(np.unique(ids)) != len(ids))):
                    raise ValueError("Target trial_id must match window_trial_id in bundle order.")
                matched.append("trial_id")
            else:
                raise ValueError("Bundle has no trial IDs. Supply matching physical window_times_s.")
    if not matched:
        raise ValueError("Supply matching trial_id or physical window_times_s. Row order alone is ambiguous.")
    return "+".join(matched)


def target_fields(targets) -> dict:
    """Resolve the same target names for single- and multi-variable analyses."""
    if "target_meta_json" in targets:
        fields = json.loads(str(targets["target_meta_json"].item()))
        if not isinstance(fields, dict) or not fields or not all(isinstance(v, dict) for v in fields.values()):
            raise ValueError("target_meta_json must map target keys to metadata objects.")
        missing = set(fields).difference(targets.files)
        if missing:
            raise ValueError(f"Missing arrays named in target_meta_json: {sorted(missing)}.")
        return fields
    fields = {k: {"kind": v} for k, v in (("labels", "classification"), ("targets", "regression"))
              if k in targets}
    if not fields:
        raise ValueError("Supply one row per bundle window in labels or targets. "
                         "For named arrays use target_meta_json. Event rows need a window-level target first.")
    return fields


def _ids(values: np.ndarray, n: int, name: str) -> np.ndarray:
    ids = np.asarray(values)
    if ids.shape != (n,) or ids.dtype.kind not in "iufUS":
        raise ValueError(f"{name} must be a vector of {n} numeric or string IDs.")
    if ids.dtype.kind == "f" and not np.isfinite(ids).all():
        raise ValueError(f"Non-finite {name}.")
    return np.unique(ids, return_inverse=True)[1].reshape(-1)


def cohort_splits(
    subjects: np.ndarray,
    sessions: np.ndarray,
    splits: np.ndarray,
    *,
    scheme: str,
    train_split: str = "train",
    test_split: str | None = None,
    labels: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out subjects or sessions, or use two named source splits with disjoint sessions.

    Pass labels for stratified subject folds only after aggregating to one row per person.
    """
    # Preserve missing IDs such as None instead of coercing them to the string "None".
    subjects, sessions, splits = (np.asarray(v, dtype=object) for v in (subjects, sessions, splits))
    if subjects.ndim != 1 or not subjects.size or subjects.shape != sessions.shape or subjects.shape != splits.shape:
        raise ValueError("Expected nonempty subjects, sessions and splits vectors of equal length.")
    owners = {}
    for person, session, split in zip(subjects, sessions, splits):
        if not all(isinstance(v, str) and v.strip() for v in (person, session)) or not isinstance(split, str):
            raise ValueError("Use nonempty string subject and session IDs and string split labels.")
        if owners.setdefault(session, person) != person:
            raise ValueError(f"Session {session!r} maps to multiple subjects.")

    if scheme == "subject" and labels is not None:
        labels = np.asarray(labels)
        if labels.shape != subjects.shape or len(set(subjects)) != len(subjects):
            raise ValueError("Stratified subject folds require one feature row and one label per subject.")
        counts = np.unique(labels, return_counts=True)[1]
        if len(counts) < 2 or counts.min() < 2:
            raise ValueError("Stratification requires at least two classes with two subjects each.")
        cv = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=33)
        return list(cv.split(subjects, labels))
    if scheme in ("subject", "session"):
        groups = subjects if scheme == "subject" else sessions
        n = len(set(groups))
        if n < 2:
            raise ValueError(f"At least two distinct {scheme} IDs are required.")
        return list(GroupKFold(n_splits=min(5, n)).split(groups, groups=groups))

    if scheme not in ("original", "within_subject", "cross_subject"):
        raise ValueError(f"Unknown cohort scheme {scheme!r}.")
    if not all(isinstance(v, str) and v.strip() for v in (train_split, test_split)) or train_split == test_split:
        raise ValueError("Specify distinct nonempty train_split and test_split names.")
    train, test = np.flatnonzero(splits == train_split), np.flatnonzero(splits == test_split)
    if not train.size or not test.size:
        raise ValueError(f"Expected rows in both {train_split!r} and {test_split!r}.")
    if set(sessions[train]).intersection(sessions[test]):
        raise ValueError("A session appears in both training and test splits.")
    if scheme == "original":
        return [(train, test)]

    folds = []
    for person in sorted(set(subjects[test])):
        same = subjects[train] == person
        selected = train[same if scheme == "within_subject" else ~same]
        if not selected.size:
            raise ValueError(f"No {scheme} training data for test subject {person!r}.")
        folds.append((selected, test[subjects[test] == person]))
    return folds


def _purge(times: np.ndarray, train: np.ndarray, test: np.ndarray, gap_s: float = 0.) -> np.ndarray:
    """Keep disjoint half-open intervals, including gaps between held-out blocks."""
    if not len(test) or not len(train):
        return train
    # test is already ordered by start within this recording. A prefix maximum
    # also handles nested windows. Avoid a quadratic train-by-test matrix.
    starts, ends = times[test].T
    last = np.searchsorted(starts, times[train, 1] + gap_s - TIME_TOL) - 1
    overlaps = (last >= 0) & (np.maximum.accumulate(ends)[last] > times[train, 0] - gap_s + TIME_TOL)
    return train[~overlaps]


@dataclass
class WindowCV:
    times: np.ndarray
    records: list[np.ndarray]
    splits: list[tuple[np.ndarray, np.ndarray]]
    summary: dict

    @property
    def test_rows(self) -> np.ndarray:
        """Rows with out-of-sample predictions, excluding training-only windows."""
        return np.concatenate([test for _, test in self.splits])

    def lag_pairs(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Index pairs within a recording. Positive lag means X precedes Y."""
        k = abs(step)
        left = np.concatenate([r[: max(0, len(r) - k)] for r in self.records])
        right = np.concatenate([r[k:] for r in self.records])
        return (left, right) if step >= 0 else (right, left)

    def shifts(self, limit: int) -> Iterator[np.ndarray]:
        """Shift within each recording, preserving explicitly supplied fold membership."""
        if limit < 1:
            raise ValueError("Specify a positive number of circular shifts.")
        records = self.records
        self.summary.setdefault("shift_scope", "within recording")
        if self.summary["scheme"] == "predefined":
            # Never train a shifted control on labels from a user-held-out set.
            fold = np.full(len(self.times), -1)
            for i, (_, test) in enumerate(self.splits):
                fold[test] = i
            records = [r[fold[r] == i] for r in self.records for i in np.unique(fold[r])]
            if "predefined fold" not in self.summary["shift_scope"]:
                self.summary["shift_scope"] += " and predefined fold"
        shortest = min(map(len, records))
        if shortest < 2:
            raise ValueError("Circular controls require at least two windows per recording per predefined "
                             "fold, including training-only rows. Use an unshifted readout for smaller sets.")
        minimum = min(shortest // 2, max(2, shortest // 8))
        steps = np.arange(minimum, shortest - minimum + 1)
        if len(steps) > limit:
            steps = np.random.default_rng(42).choice(steps, size=limit, replace=False)
        for step in steps:
            order = np.empty(len(self.times), dtype=int)
            for r in records:
                order[r] = np.roll(r, step)
            yield order


def make_window_cv(
    window_times_s: np.ndarray,
    groups: np.ndarray | None = None,
    recording_ids: np.ndarray | None = None,
    *,
    fold: np.ndarray | None = None,
    independent_trials: bool = False,
    gap_s: float = 0.,
) -> WindowCV:
    """Split by group or contiguous block, then remove shared recording time."""
    if not np.isfinite(gap_s) or gap_s < 0:
        raise ValueError("gap_s must be finite and nonnegative.")
    times = np.asarray(window_times_s, dtype=np.float64)
    if times.ndim != 2 or times.shape[1] != 2 or len(times) < 4:
        raise ValueError("Expected window_times_s [W, 2] with at least four windows.")
    n = len(times)
    if not np.isfinite(times).all() or np.any(times[:, 1] <= times[:, 0]):
        raise ValueError("Window endpoints must be finite with end > start.")
    ids = np.zeros(n, dtype=int) if recording_ids is None else _ids(recording_ids, n, "recording_ids")
    # Explicitly grouped trials may share timestamps. Lag analyses need strict order.
    tied = independent_trials and (fold is not None or groups is not None or recording_ids is not None)
    by_record = np.lexsort((times[:, 0], ids))
    records = np.split(by_record, np.flatnonzero(np.diff(ids[by_record])) + 1)
    steps = np.concatenate([np.diff(times[r, 0]) for r in records])
    if not tied and np.any(steps <= 0):
        raise ValueError("Window starts must increase within each recording. Supply recording_ids for separate clocks.")
    overlap = any(np.any(times[r[1:], 0] + TIME_TOL < np.maximum.accumulate(times[r[:-1], 1])) for r in records)

    if fold is not None:
        fold = np.asarray(fold)
        if groups is not None or fold.shape != (n,) or fold.dtype.kind not in "iu" or np.any(fold < -1):
            raise ValueError("Use either groups or integer fold IDs per window (-1 for training only).")
        levels = np.unique(fold[fold >= 0])
        if not levels.size:
            raise ValueError("fold must include held-out windows.")
        scheme = "predefined"
        raw = ((np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in levels)
    elif groups is None and len(records) == 1:
        scheme = "contiguous"
        by_time = records[0]
        chunks = KFold(n_splits=min(5, max(2, n // 3))).split(by_time)
        raw = ((by_time[train], by_time[test]) for train, test in chunks)
    else:
        scheme = "group"
        group_ids = ids if groups is None else _ids(groups, n, "groups")
        count = int(group_ids.max()) + 1
        if count < 2:
            raise ValueError("At least two groups are required. Omit groups to split by time.")
        raw = GroupKFold(n_splits=min(5, count)).split(times, groups=group_ids)

    splits = []
    folds = []
    for tr, te in raw:
        held_out = np.zeros(n, dtype=bool)
        held_out[te] = True
        keep = np.concatenate([_purge(times, r[~held_out[r]], r[held_out[r]], gap_s) for r in records])
        if len(keep) < 2:
            raise ValueError(
                f"Fold {len(folds) + 1} has {len(keep)} training windows after excluding overlaps. "
                "Use shorter windows, longer recordings or contiguous groups."
            )
        splits.append((keep, te))
        folds.append({"train": len(keep), "test": len(te), "purged": len(tr) - len(keep)})
        if fold is not None:
            folds[-1]["fold_id"] = int(fold[te[0]])
    summary = {
        "scheme": scheme,
        "n_test": sum(len(test) for _, test in splits),
        "recordings": len(records),
        "overlapping_windows": overlap,
        "gap_s": gap_s,
        "median_window_s": float(np.median(times[:, 1] - times[:, 0])),
        "median_stride_s": float(np.median(steps)) if len(steps) else None,
        "folds": folds,
    }
    return WindowCV(times, records, splits, summary)
