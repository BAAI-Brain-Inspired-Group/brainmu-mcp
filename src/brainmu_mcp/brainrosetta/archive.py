"""Read the Neurotoken v1 file layout without executing templates or unpacking archives."""
from __future__ import annotations

import io
import json
import tarfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..array_io import BundleWriter
from ..representations.alignment import intervals, left_edge


def _name(value):
    if not isinstance(value, str) or not value or value in (".", "..") or Path(value).name != value:
        raise ValueError("Expected a single filename or identifier.")
    return value


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return data


def _session(manifest, session_id):
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict) or any(
        tokenizer.get(key) != path for key, path in (
            ("codebook", "tokenizer/codebook.npz"), ("codebook_metadata", "tokenizer/codebook_metadata.json")
        )
    ):
        raise ValueError("Unexpected tokenizer paths in manifest.json.")
    row = next((s for s in manifest["sessions"] if s["session_id"] == session_id), None)
    if row is None or row.get("path") != f"sessions/{session_id}":
        raise ValueError("Expected one matching session_id with its canonical path in manifest.json.")
    return row


def _local(root, path):
    file = (root / path).resolve()
    if not file.is_relative_to(root):
        raise ValueError("Dataset member points outside the dataset directory.")
    return file


def _manifest(root):
    if not _local(root, "manifest.json").is_file():
        raise ValueError("Expected the BrainRosetta dataset directory containing manifest.json and sessions/.")
    manifest = _read(_local(root, "manifest.json"))
    rows = manifest.get("sessions")
    if manifest.get("schema_version") != "neurotoken_dataset_v1" or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a neurotoken_dataset_v1 directory with sessions.")
    if not all(isinstance(s, dict) for s in rows):
        raise ValueError("Expected a sessions list in manifest.json.")
    ids = [_name(s["session_id"]) for s in rows]
    if len(set(ids)) != len(rows) or len(rows) != manifest["num_sessions"]:
        raise ValueError("Duplicate session_id or inconsistent num_sessions.")
    return manifest


def _metadata(root, manifest, session_id):
    row = _session(manifest, _name(session_id))
    path = _local(root, row["path"] + "/token_metadata.json")
    if not path.is_file():
        raise FileNotFoundError(f"No local metadata for {session_id}. Check local_session_ids or download this session.")
    meta = _read(path)
    shards = row["data_files"]
    if (not shards or len(set(shards)) != len(shards) or shards != meta["data_files"]
            or not all(_name(f).endswith(".tar") for f in shards)
            or meta.get("session_id") != session_id or meta.get("schema_version") != "neurotoken_session_v1"):
        raise ValueError("Session identity, schema or archive list mismatch.")
    if meta["species"] != manifest["species"] or set(row["modalities"]) != set(meta["modalities"]):
        raise ValueError("Dataset and session species or modalities disagree.")
    subject_id = row.get("subject_id")
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError(f"Missing subject ID in {session_id}.")
    subject_file = _local(root, row["path"] + "/session_metadata.json")
    subject = _read(subject_file).get("Subject", {}) if subject_file.is_file() else {}
    if not isinstance(subject, dict):
        raise ValueError(f"Expected a Subject object for {session_id}.")
    for field, source, key in (("token_metadata.subject_id", meta, "subject_id"), ("Subject.ID", subject, "ID")):
        if key in source and (source[key] is None or str(source[key]) != subject_id):
            raise ValueError(f"{field} differs from the catalog for {session_id}. Check subject IDs before grouping.")
    return row, meta, subject


def local_session_ids(root, doc):
    """Require metadata and all catalog shards on disk, without scanning their contents."""
    present = {p.parent.name for p in _local(root, "sessions").glob("*/token_metadata.json")}
    return [r["session_id"] for r in doc["sessions"]
            if r["session_id"] in present and r["path"] == f"sessions/{r['session_id']}"
            and r["data_files"] and all(_local(root, r["path"] + "/" + _name(name)).is_file()
                                       for name in ["token_metadata.json", *r["data_files"]])]


def _rejection(info, modality):
    if info["is_bad"] or info.get("is_bad_by_modality", {}).get(modality):
        return "bad_samples"
    if info.get("sample_interval_metadata", {}).get("expert_rejected_trial"):
        return "expert_rejected"
    return None


def _next(total, offset, limit):
    return offset + limit if offset + limit < total else None


def _sample_metadata(root, row):
    """Read only sample and event metadata, even when a shard contains large arrays."""
    suffixes = {"events": ".events_info.json", "info": ".sample_info.json"}
    seen = set()
    for filename in row["data_files"]:
        with tarfile.open(_local(root, row["path"] + "/" + filename), "r:") as tar:
            for key, members in _members(tar, suffixes).items():
                if key in seen or members.keys() != suffixes.keys():
                    raise ValueError(f"Incomplete or duplicate sample metadata for {key}.")
                seen.add(key)
                with tar.extractfile(members["info"]) as info, tar.extractfile(members["events"]) as events:
                    yield key, json.load(info), json.load(events)


def _event_value(event):
    """Keep missing observations distinct from literal labels such as 'None' and '0'."""
    value = event.get("value")
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = str(value)
    return text if text.strip() else ""


def _count_entries(counts, row, modalities, info, events, event_type):
    labels = [_event_value(event) for event in events if event["type"] == event_type]
    for modality in modalities:
        key = info["split"], modality
        if key not in counts:
            counts[key] = dict(subject_id=row["subject_id"], session_id=row["session_id"], split=info["split"],
                               modality=modality, entries=0, accepted=0, label_counts=Counter(), omitted_entries=0)
        result = counts[key]
        result["entries"] += len(labels)
        if _rejection(info, modality):
            continue
        result["accepted"] += len(labels)
        values = result["label_counts"]
        for value in labels:
            if value and len(value) <= 128 and (value in values or len(values) < 16):
                values[value] += 1
            else:
                result["omitted_entries"] += 1


def inspect_dataset(dataset_dir, session_id=None, *, offset=0, limit=50, event_type=None):
    """Page through the archive. Optionally count one event type after sample QC by split and modality."""
    if event_type is not None and (not isinstance(event_type, str) or not event_type.strip()):
        raise ValueError("Supply a nonempty event_type.")
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError("Use a nonnegative offset and a limit of 1 to 200.")
    root = Path(dataset_dir).expanduser().resolve()
    doc = _manifest(root)
    local = local_session_ids(root, doc)
    ids = [s["session_id"] for s in doc["sessions"]]
    report = {"status": "ok", "dataset_dir": str(root), "dataset": doc["dataset_name"], "species": doc["species"],
              "modalities": doc["modalities"], "catalog_sessions": len(ids),
              "local_sessions": len(local),
              "codebook_files_present": all(_local(root, doc["tokenizer"][k]).is_file()
                                            for k in ("codebook", "codebook_metadata")),
              "weights_sha256": doc["tokenizer"]["weights_sha256"]}
    if session_id is None:
        report.update(session_ids=ids[offset:offset+limit], local_session_ids=local[offset:offset+limit],
                      next_offset=_next(len(ids), offset, limit), next_local_offset=_next(len(local), offset, limit),
                      local_scope="Metadata and all catalog shards present. Pass selected local_session_ids as "
                                  "cohort.session_ids or inspect one session_id for quality and modality details.")
        if event_type is None:
            return report

    coverage = []
    for sid in ([session_id] if session_id is not None else report["local_session_ids"]):
        row, meta, subject = _metadata(root, doc, sid)
        entries = {}
        sample_ids = []
        examples, splits = {}, set()
        events_by_type = {}
        qc = {k: Counter(accepted=0, bad_samples=0, expert_rejected=0) for k in meta["tokens"]}
        durations = {}
        anchored = True
        for key, info, events in _sample_metadata(root, row):
            if event_type:
                _count_entries(entries, row, qc, info, events, event_type)
            if session_id is None:
                continue
            sample_ids.append(key)
            splits.add(info["split"])
            anchored &= "start_time_seconds" in info
            for modality, counts in qc.items():
                counts[_rejection(info, modality) or "accepted"] += 1
                n = info["original_data_shape"][modality][-1]
                duration = n / float(meta["tokens"][modality]["sfreq_hz"])
                low, high = durations.get(modality, [duration, duration])
                durations[modality] = [min(low, duration), max(high, duration)]
            for event in events:
                name = event["type"]
                summary = events_by_type.setdefault(name, {"entries": 0})
                summary["entries"] += 1
                if event.get("end_time") is not None:
                    duration = float(event["end_time"]) - float(event["start_time"])
                    if np.isfinite(duration):
                        bounds = summary.setdefault("duration_range_s", [duration, duration])
                        bounds[:] = min(bounds[0], duration), max(bounds[1], duration)
                values = examples.setdefault(name, [])
                value = _event_value(event)
                if value and len(value) <= 128 and len(values) < 8 and value not in values:
                    values.append(value)
        coverage.extend(entries.values())
        if session_id is None:
            continue
        if subject:
            report["subject_fields"] = sorted(subject)
        names = sorted(examples)[offset:offset+limit]
        report.update(sample_ids=sample_ids[offset:offset+limit], sample_count=len(sample_ids),
                      next_offset=_next(max(len(sample_ids), len(examples)), offset, limit),
                      event_types=names, event_type_count=len(examples),
                      event_examples={name: examples[name] for name in names},
                      events={name: events_by_type[name] for name in names}, splits=sorted(splits),
                      event_scope="Before QC. Entries are local to archive samples and can repeat or be clipped. "
                                  "Examples omit missing values and values over 128 characters.",
                      clock_source="sample_start_seconds" if anchored else "trial_order")
        report.update(session_id=session_id, subject_id=row["subject_id"], data_files=row["data_files"],
                      tokens={key: {"entry": value["tokenizer_entry"], "sfreq_hz": value["sfreq_hz"],
                                    "sample_qc": dict(qc[key]), "sample_duration_range_s": durations.get(key),
                                    "segment_stats_declared": "segment_stats" in value,
                                    **value["summary"]} for key, value in meta["tokens"].items()})
    if event_type:
        report["event_coverage"] = dict(
            event_type=event_type, scope="entire session" if session_id is not None else "current local_session_ids page",
            unit="Sample-local event entries can be fragments of a trial. accepted counts entries after sample QC "
                 "before token selection. label_counts lists up to 16 nonempty values of at most 128 characters per row. "
                 "omitted_entries counts accepted entries without a listed value.",
            rows=coverage)
    return report


def _codebook(root, doc):
    spec = doc["tokenizer"]
    meta = _read(_local(root, spec["codebook_metadata"]))
    if (not spec.get("weights_sha256") or meta["weights_sha256"] != spec["weights_sha256"]
            or meta["species"] != doc["species"]):
        raise ValueError("Codebook weight identity or species does not match the manifest.")
    with np.load(_local(root, spec["codebook"]), allow_pickle=False) as z:
        book = z["codebook_normalized"]
    if (book.shape != (8, 4096, 8) or book.dtype != np.float32 or
            not np.allclose(np.linalg.norm(book, axis=-1), 1., atol=1e-5)):
        raise ValueError("Expected normalized float32 codebook [8,4096,8].")
    return book


def lookup(book, ids):
    """Concatenate the eight independent 8-D codebook entries in book order."""
    return book[np.arange(8), ids].reshape(*ids.shape[:-1], 64)


@dataclass
class SegmentStats:
    """One row per encoder segment, in archive channel order."""
    token_stops: np.ndarray
    times: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    valid: np.ndarray


@dataclass
class Sample:
    key: str
    info: dict
    events: list
    ids: np.ndarray
    times: np.ndarray  # Original closed intervals in seconds relative to this sample.
    segments: SegmentStats | None = None

    def coverage(self, hz):
        """Convert closed observation times to half-open coverage, snapping adjacent ticks."""
        times = self.times.astype(np.float64)
        times[:, 1] += 1 / hz
        contiguous = np.abs(times[:-1, 1] - times[1:, 0]) < 0.01 / hz
        times[:-1, 1][contiguous] = times[1:, 0][contiguous]
        if (times[:-1, 1] > times[1:, 0]).any():
            raise ValueError(f"Overlapping token intervals in {self.key}.")
        return times


def _members(tar, suffixes):
    # Index member headers, never extract archive paths. Members need not be adjacent.
    groups = {}
    for member in tar:
        for name, suffix in suffixes.items():
            if member.name.endswith(suffix):
                key = member.name[:-len(suffix)]
                if not _name(key) or not member.isfile() or member.size > 512 * 1024**2:
                    raise ValueError(f"Invalid or oversized archive member for {name}.")
                fields = groups.setdefault(key, {})
                if name in fields:
                    raise ValueError(f"Duplicate {name} in sample {key}.")
                fields[name] = member
                break
    return groups


def _load_array(tar, member):
    with tar.extractfile(member) as file:
        # NumPy checks fileno() on the tar reader, which has no backing descriptor.
        return np.load(io.BytesIO(file.read()), allow_pickle=False)


class Session:
    """One modality of a session. Iteration keeps only one sample's arrays in memory."""

    def __init__(self, dataset_dir, session_id, modality=None):
        root = Path(dataset_dir).expanduser().resolve()
        self.manifest = _manifest(root)
        self.row, meta, self.subject = _metadata(root, self.manifest, session_id)
        self.path = _local(root, self.row["path"])
        entries = meta["tokens"]
        if modality is None and len(entries) == 1:
            modality = next(iter(entries))
        if modality not in entries:
            raise ValueError(f"Choose a token modality from {sorted(entries)}.")
        self.modality = modality
        self.info = entries[modality]
        self.entry = self.info["tokenizer_entry"]
        self.hz = float(self.info["sfreq_hz"])
        axes = self.info["token_id"]["axes"]
        spatial_names = [a["name"] for a in axes[:-2]]
        if (not np.isfinite(self.hz) or self.hz <= 0
                or spatial_names not in (["position_patch"], ["x_patch", "y_patch", "z_patch"])
                or axes[-2]["name"] != "time_patch" or axes[-1]["name"] != "codebook"
                or axes[-1]["size"] != 8 or axes[-1]["codebook_size"] != 4096
                or self.info["token_timestamps"]["interval"] != "closed_[first_sample_time_s,last_sample_time_s]"):
            raise ValueError("Unsupported token axes, sampling frequency or timestamp convention.")
        self.spatial = tuple(int(a["size"]) for a in axes[:-2])
        self.patch = tuple(int(a["patch_size"]) for a in axes[:-1])
        if min(*self.patch, *self.spatial) < 1:
            raise ValueError("Token axes and patches must have positive sizes.")
        self.book = _codebook(root, self.manifest)
        self.static = None
        if len(self.spatial) == 3:
            stats = self.info["static_stats"]
            self.static = np.load(_local(self.path, stats["file"]), allow_pickle=False)
            if (self.static.shape != (*self.spatial, 8) or self.static.dtype != np.uint16
                    or self.static.max() >= 4096 or self.static.any(-1).sum() != stats["active_brain_cells"]):
                raise ValueError("Invalid fMRI static token grid or ambiguous active patch count.")
        else:
            self.channels = json.loads(_local(self.path, self.info["channels_file"]).read_text(encoding="utf-8"))
            if not self.channels or len(self.channels) != axes[0]["n_channels"]:
                raise ValueError("Channel count differs from token_metadata.json.")
            self.rows = np.array([c["row"] for c in self.channels])
            self.slots = np.array([c["slot"] for c in self.channels])
            if (self.rows.dtype.kind not in "iu" or self.slots.dtype.kind not in "iu"
                    or self.rows.min() < 0 or self.rows.max() >= self.spatial[0] * self.patch[0]
                    or self.slots.min() < 0 or self.slots.max() >= len(self.info["slots"])
                    or len(set(zip(self.rows, self.slots))) != len(self.channels)):
                raise ValueError("Invalid or duplicate channel rows and slots.")

    def _validate(self, sample):
        ids, ts = sample.ids, sample.times
        source = sample.info["original_data_shape"][self.modality]
        n = source[-1]
        expected = (np.multiply(self.spatial, self.patch[:-1]).tolist()
                    if self.static is not None else [len(self.channels)])
        if (not isinstance(n, int) or n < 1 or source[:-1] != expected or ids.dtype != np.uint16
                or ts.ndim != 2 or len(ts) != (n + self.patch[-1] - 1) // self.patch[-1]
                or ids.shape != (*self.spatial, len(ts), 8) or not ids.size or ids.max() >= 4096):
            raise ValueError(f"Bad token shape, dtype or code index in {sample.key}.")
        if (ts.shape != (ids.shape[-2], 2) or ts.dtype.kind != "f" or not np.isfinite(ts).all()
                or (ts[:, 1] < ts[:, 0]).any() or (ts[1:, 0] <= ts[:-1, 1]).any()):
            raise ValueError(f"Invalid closed token timestamps in {sample.key}.")
        if not isinstance(sample.info.get("is_bad"), bool) or not isinstance(sample.info.get("split"), str):
            raise ValueError(f"Expected a Boolean is_bad and string split in {sample.key}.")
        if self.static is not None:
            # Zero is a legal ID. Use occupancy only after checking the declared static support.
            if not np.all(ids.any(-1) == self.static.any(-1)[..., None]):
                raise ValueError(f"Dynamic and static patch support differs in {sample.key}.")
        if not isinstance(sample.events, list):
            raise ValueError(f"Expected an event list in {sample.key}.")

    def _segments(self, sample, rows):
        """Validate both index systems before linking any token to a segment."""
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Expected a segment_stats list in {sample.key}.")
        n = sample.info["original_data_shape"][self.modality][-1]
        indices = np.asarray([[r.get(k) for k in ("start_token_index", "end_token_index",
                                                "start_sample_index", "end_sample_index")] for r in rows])
        start, stop, first, last = indices.T
        width = self.patch[-1]
        if (indices.dtype.kind not in "iu" or first[0] != 0 or last[-1] != n or (last <= first).any()
                or (first[1:] != last[:-1]).any() or (start != first // width).any()
                or (first % width).any() or (stop != (last + width - 1) // width).any()):
            raise ValueError(f"Segment bounds disagree with sample or token coverage in {sample.key}.")
        coverage = sample.coverage(self.hz)
        times = np.column_stack((coverage[start, 0], coverage[stop - 1, 1]))
        times += float(sample.info.get("start_time_seconds", 0.))
        mean, scale = (np.asarray([r.get(k) for r in rows], dtype=np.float64) for k in ("mean", "scale"))
        valid = _valid_channels(self, sample)
        if (mean.shape != (len(rows), len(valid)) or scale.shape != mean.shape
                or not np.isfinite(mean[:, valid]).all() or not np.isfinite(scale[:, valid]).all()
                or (scale[:, valid] < 0).any()):
            raise ValueError(f"Invalid per-channel segment statistics in {sample.key}.")
        return SegmentStats(stop, times, mean, scale, valid)

    def __iter__(self):
        suffixes = {"info": ".sample_info.json", "events": ".events_info.json"}
        if self.static is None and "segment_stats" in self.info:
            pattern = self.info["segment_stats"]["member"]
            if not pattern.startswith("<sample_id>.") or not pattern.endswith(".json"):
                raise ValueError("Expected a sample member template for segment_stats.")
            suffixes["segments"] = pattern.removeprefix("<sample_id>")
        for name, field in (("ids", "token_id"), ("times", "token_timestamps")):
            pattern = self.info[field]["member"]
            if not pattern.startswith("<sample_id>.") or not pattern.endswith(".npy"):
                raise ValueError(f"Expected a sample member template for {field}.")
            suffixes[name] = pattern.removeprefix("<sample_id>")
        seen = set()
        count = 0
        for filename in self.row["data_files"]:
            with tarfile.open(_local(self.path, filename), "r:") as tar:
                for key, members in _members(tar, suffixes).items():
                    if key in seen or members.keys() != suffixes.keys():
                        raise ValueError(f"Incomplete or duplicate sample {key}.")
                    seen.add(key)
                    with tar.extractfile(members["info"]) as info, tar.extractfile(members["events"]) as events:
                        sample = Sample(key, json.load(info), json.load(events), _load_array(tar, members["ids"]),
                                        _load_array(tar, members["times"]))
                    self._validate(sample)
                    if "segments" in members:
                        with tar.extractfile(members["segments"]) as f:
                            sample.segments = self._segments(sample, json.load(f))
                    count += len(sample.times)
                    yield sample
        summary = self.info["summary"]
        if len(seen) != summary["n_samples"] or count != summary["n_time_tokens"]:
            raise ValueError("Sample or time-token count differs from the session summary.")


def _valid_channels(session, sample):
    bad = np.array([c["is_bad_session"] for c in session.channels], dtype=bool)
    indices = sample.info["sample_bad_channels"][session.modality]
    if any(not isinstance(i, int) or not 0 <= i < len(bad) for i in indices):
        raise ValueError(f"Invalid bad-channel index in {sample.key}.")
    bad[indices] = True
    return ~bad


def _sensor_bits(session, sample):
    valid = sample.segments.valid if sample.segments is not None else _valid_channels(session, sample)
    height = session.patch[0]
    available = np.zeros((session.spatial[0], len(session.info["slots"]) * height), bool)
    rows, slots = session.rows[valid], session.slots[valid]
    available[rows // height, slots * height + rows % height] = True
    return np.packbits(available, axis=1)


@dataclass
class Window:
    sample: Sample
    event_index: int | None
    times: np.ndarray
    ids: np.ndarray
    coords: np.ndarray
    sensor_bits: np.ndarray | None
    centers: np.ndarray
    bounds_s: np.ndarray
    incomplete: bool

    @property
    def trial_id(self):
        return self.sample.key if self.event_index is None else f"{self.sample.key}#{self.event_index}"

    @property
    def event_label(self):
        value = _event_value(self.sample.events[self.event_index])
        if not value:
            raise ValueError(f"Missing label for {self.trial_id}.")
        return value

    @property
    def context_bounds_s(self):
        """Earliest and latest segment boundaries touched by the selected time patches."""
        stats = self.sample.segments
        if stats is None:
            return None
        patches = self.coords[:, 1]
        a, b = np.searchsorted(stats.token_stops, [patches.min(), patches.max()], side="right")
        return stats.times[[a, b], [0, 1]]

    def grid_means(self, session, time_bins=1):
        """Average code vectors by position patch and equal time bins. Missing cells remain NaN."""
        sums, counts = self.grid_totals(session, time_bins)
        return np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan))

    def grid_totals(self, session, time_bins):
        """Pool once so global, spatial and time means weight each observed token equally."""
        if self.coords.shape[1] != 2 or not isinstance(time_bins, int) or time_bins < 1:
            raise ValueError("Expected sensor tokens and a positive integer time_bins.")
        lo, hi = self.bounds_s
        bins = np.floor((self.centers - lo) * time_bins / (hi - lo)).astype(int).clip(0, time_bins - 1)
        # iter_windows emits position-major tokens in increasing time order within each row.
        cells = self.coords[:, 0] * time_bins + bins
        starts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1]
        count = np.bincount(cells, minlength=session.spatial[0] * time_bins)
        sums = np.zeros((len(count), 64), dtype=np.float64)
        sums[cells[starts]] = np.add.reduceat(lookup(session.book, self.ids), starts, axis=0, dtype=np.float64)
        return sums.reshape(-1, time_bins, 64), count.reshape(-1, time_bins, 1)

    def code_frequencies(self):
        """Categorical frequencies [book, ID]. Each codebook sums to one."""
        index = self.ids + np.arange(8) * 4096
        return np.bincount(index.ravel(), minlength=8*4096).reshape(8, 4096) / len(self.ids)


def iter_windows(session, *, event_type=None, event_window_s=None, time_mode="center", counts=None):
    """Filter each event within its own sample, even if a neighboring sample overlaps it."""
    if time_mode not in ("center", "contained"):
        raise ValueError("Use center or contained for event selection.")
    if event_window_s is not None and not event_type:
        raise ValueError("event_window_s requires event_type.")
    bounds = intervals([event_window_s], "event_window_s")[0] if event_window_s is not None else None
    if counts is None:
        counts = {}
    counts.update(bad_samples=0, expert_rejected=0, no_event=0, empty_windows=0)
    for sample in session:
        info = sample.info
        reason = _rejection(info, session.modality)
        if reason:
            counts[reason] += 1
            continue
        indices = [i for i, e in enumerate(sample.events) if e["type"] == event_type] if event_type else [None]
        if not indices:
            counts["no_event"] += 1
            continue
        if session.static is None:
            bits = _sensor_bits(session, sample)
            active = bits.any(-1)
        else:
            active = session.static.any(-1)
        # Closed first/last observations determine the center. Only coverage gets the extra tick.
        centers = sample.times.mean(axis=1, dtype=np.float64)
        times = sample.coverage(session.hz)
        origin = float(info.get("start_time_seconds", 0.))
        intervals(times + origin, "token coverage")
        for index in indices:
            lo, hi = times[0, 0], times[-1, 1]
            keep = np.ones(len(times), bool)
            if index is not None:
                event = sample.events[index]
                start = float(event["start_time"])
                span = [start, event["end_time"]] if bounds is None else start + bounds
                lo, hi = intervals([span], "event span (or supply event_window_s)")[0]
                if time_mode == "contained":
                    keep = (times[:, 0] >= left_edge(lo)) & (times[:, 1] <= -left_edge(-hi))
                else:
                    keep = (centers >= left_edge(lo)) & (centers < left_edge(hi))
            cells = np.nonzero(active[..., None] & keep)
            if not len(cells[-1]):
                counts["empty_windows"] += 1
                continue
            if session.static is None:
                coords = np.column_stack(cells)
                observed = bits[cells[0]]
            else:
                coords = np.column_stack((cells[-1], *cells[:-1]))
                observed = None
            # Compare the request with sample coverage, not the edges of the selected patches.
            incomplete = lo < times[0, 0] - 1e-6 or hi > times[-1, 1] + 1e-6
            yield Window(sample, index, times[cells[-1]] + origin, sample.ids[cells], coords.astype(np.int32),
                         observed, centers[cells[-1]] + origin, np.array([lo, hi]) + origin, bool(incomplete))


def _geometry(session, n_times):
    if session.static is not None:
        src = np.asarray(session.info["center_crop_slices"])
        shape = np.asarray(session.info["source_volume_shape"])
        size = np.multiply(session.spatial, session.patch[:-1])
        if (src.shape != (3, 2) or shape.shape != (3,) or src.dtype.kind not in "iu"
                or (src[:, 0] < 0).any() or (src[:, 1] > shape).any() or not np.array_equal(src[:, 1]-src[:, 0], size)):
            raise ValueError("Invalid fMRI crop geometry.")
        return {"grid_shape": [n_times, *session.spatial], "patch_shape": [session.patch[-1], *session.patch[:-1]],
                "volume_placement": {"source": src.tolist(), "destination": [[0, int(n)] for n in size]},
                "source_volume_shape": shape.tolist(), "support": "patch_only"}, {}
    channels = session.channels
    arrays = {"channel_rows": session.rows, "channel_slots": session.slots,
              "channel_names": np.array([c["channel_name"] for c in channels], str),
              "channel_units": np.array([c.get("physical_unit") or "" for c in channels], str),
              "channel_groups": np.array([c["channel_type"] for c in channels], str),
              "channel_coord_source": np.array([c.get("coord_source") or "" for c in channels], str)}
    regions = np.array([c.get("brain_region") or "" for c in channels], str)
    if np.any(regions != ""):
        arrays["channel_regions"] = regions
    geometry = {"grid_shape": [*session.spatial, n_times], "patch_shape": list(session.patch),
                "n_channels": len(channels), "region_labels": sorted(set(regions.tolist()) - {""})}
    xyz = np.array([[c.get(k) for k in "xyz"] for c in channels], dtype=float)
    if np.isfinite(xyz).all(axis=1).any():
        arrays["channel_xyz"] = xyz
        geometry["xyz_unit"] = "m"
    return geometry, arrays


def import_session(dataset_dir, session_id, output_dir, *, modality=None, event_type=None, event_window_s=None,
                   time_mode="center", target_kind="classification"):
    """Import existing v1 IDs into a selectable NeuralBundle without calling a model."""
    if target_kind not in ("classification", "regression") or (target_kind == "regression" and not event_type):
        raise ValueError("Use classification for event labels or specify event_type and regression for numeric targets.")
    started = time.time()
    session = Session(dataset_dir, session_id, modality)
    dest = Path(output_dir).expanduser().resolve()
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty output_dir for the imported bundle.")
    counts = {}
    fields = {"window_sample_id": [], "window_split": [], "window_trial_id": [], "window_times_s": []}
    if event_type:
        fields.update(window_event_value=[], window_event_onset_s=[], window_event_end_s=[],
                      window_requested_times_s=[], window_incomplete=[])
    offsets = [0]
    n_segments = 0
    n_times = 0
    anchored = True
    after = []
    with BundleWriter.create(dest) as writer:
        for w in iter_windows(session, event_type=event_type, event_window_s=event_window_s,
                              time_mode=time_mode, counts=counts):
            info = w.sample.info
            anchored &= "start_time_seconds" in info
            n_times = max(n_times, len(w.sample.times))
            writer.append("coordinates_flat", w.coords)
            writer.append("ids_flat", w.ids)
            writer.append("token_times_s_flat", w.times)
            writer.append("token_centers_s_flat", w.centers)
            if w.sensor_bits is not None:
                writer.append("token_sensor_bits", w.sensor_bits)
            stats = w.sample.segments
            if stats is not None:
                after.append(float(w.context_bounds_s[1] - w.bounds_s[1]))
                # Multiple event windows can reference the same encoding segment.
                if not fields["window_sample_id"] or fields["window_sample_id"][-1] != w.sample.key:
                    writer.append("segment_times_s", stats.times)
                    writer.append("segment_mean", stats.mean)
                    writer.append("segment_scale", stats.scale)
                    writer.append("segment_channel_valid", np.broadcast_to(stats.valid, stats.mean.shape))
                    n_segments += len(stats.times)
                index = np.searchsorted(stats.token_stops, w.coords[:, 1], side="right")
                writer.append("segment_indices_flat", index + (n_segments - len(stats.times)))
            # Keep the shared codebook once. Never materialize a session-wide [N,64] array.
            total = np.zeros((1, 64), np.float64)
            for i in range(0, len(w.ids), 16384):
                total += lookup(session.book, w.ids[i:i + 16384]).sum(axis=0, dtype=np.float64)
            writer.append("window_codevec_mean.npy", (total / len(w.ids)).astype(np.float32))
            offsets.append(offsets[-1] + len(w.ids))
            fields["window_trial_id"].append(w.trial_id)
            fields["window_sample_id"].append(w.sample.key)
            fields["window_split"].append(info["split"])
            fields["window_times_s"].append([w.times[:, 0].min(), w.times[:, 1].max()])
            if event_type:
                event = w.sample.events[w.event_index]
                origin = float(info.get("start_time_seconds", 0.))
                fields["window_event_value"].append(w.event_label)
                fields["window_requested_times_s"].append(w.bounds_s)
                fields["window_incomplete"].append(w.incomplete)
                fields["window_event_onset_s"].append(origin + float(event["start_time"]))
                end = event.get("end_time")
                fields["window_event_end_s"].append(origin + float(end) if end is not None else np.nan)
        if len(offsets) == 1:
            raise ValueError(f"No valid {session.modality} windows. Check sample_qc, event_types and sample durations "
                             f"with inspect_brainrosetta_dataset. Skipped: {counts}.")
        geometry, arrays = _geometry(session, n_times)
        arrays.update({k: np.asarray(v) for k, v in fields.items()})
        arrays.update(codebook_normalized=session.book, window_token_offsets=np.array(offsets),
                      block_token_offsets=np.column_stack((offsets[:-1], offsets[1:])))
        if event_type:
            key, values = "labels", arrays["window_event_value"]
            if target_kind == "regression":
                key = "targets"
                try:
                    values = values.astype(np.float64)
                except ValueError as exc:
                    raise ValueError("Regression requires numeric event values. For categories use classification.") from exc
                if not np.isfinite(values).all():
                    raise ValueError("Regression requires finite numeric event values.")
            targets = dict(window_times_s=arrays["window_times_s"], trial_id=arrays["window_trial_id"],
                           target_meta_json=json.dumps({key: {"kind": target_kind, "label": event_type}}))
            targets[key] = values
            if not anchored:
                targets["recording_ids"] = arrays["window_sample_id"]
            if set(fields["window_split"]) == {"train", "test"}:
                targets["fold"] = np.where(arrays["window_split"] == "test", 0, -1)
            elif len(set(fields["window_sample_id"])) < len(offsets)-1:
                targets["groups"] = arrays["window_sample_id"]
            writer.save_npz("event_targets.npz", **targets)
        manifest = dict(bundle_type="brainrosetta_tokens_v1", entry=session.entry,
                        asset_sha256=session.manifest["tokenizer"]["weights_sha256"],
                        dataset=session.manifest["dataset_name"], session_id=session_id,
                        subject_id=session.row["subject_id"], modality=session.modality,
                        event_type=event_type, event_window_s=event_window_s, time_mode=time_mode, skipped=counts,
                        n_windows=len(offsets)-1, total_tokens=offsets[-1], blocks_per_window=1,
                        selected_rate_hz=session.hz, representations_saved=["ids", "codevec"],
                        clock_source="sample_start_seconds" if anchored else "trial_order", **geometry)
        if event_type:
            manifest["target_kind"] = target_kind
            missing = sum(fields["window_incomplete"])
            manifest["incomplete_windows"] = missing
            if missing:
                manifest["warnings"] = [
                    f"Retained {missing} event windows extending beyond their source samples. "
                    "Check window_incomplete and window_requested_times_s in tokens_and_side.npz."
                ]
            if "fold" in targets:
                manifest["event_target_split"] = dict(train="train", test="test",
                    n_train=int(np.sum(targets["fold"] == -1)), n_test=int(np.sum(targets["fold"] == 0)))
            elif len(set(fields["window_split"])) > 1:
                manifest["event_target_split"] = "Multiple named source splits. Supply explicit fold IDs to select a holdout."
        if n_segments:
            manifest["n_segments"] = n_segments
            manifest["encoding_context"] = dict(
                past_requested_end=int(np.sum(np.asarray(after) > 1e-6)),
                max_seconds_past_end=round(max(0., max(after)), 6),
                reference="Requested event interval or full sample. Tokens use full encoding segments.")
            manifest["representations_saved"].append("segment_stats")
        manifest.update(n_samples=len(set(fields["window_sample_id"])), splits=sorted(set(fields["window_split"])),
                        observation_unit="sample_event_entry" if event_type else "archive_sample")
        writer.finish(arrays, manifest, started)
    result = {"status": "ok", "bundle_dir": str(dest), "first_trial_id": fields["window_trial_id"][0], **manifest}
    if event_type:
        result.update(event_targets_npz_path=str(dest / "event_targets.npz"),
                      event_scope="One target per sample-local event entry. Entries may repeat or "
                                  "be clipped across samples. Trial IDs use sample_id#event_index.")
    return result


def reconstruct_sample(dataset_dir, session_id, sample_id, output_npz_path):
    from ..braintoken.joint import reconstruct_fmri_patches

    session = Session(dataset_dir, session_id, "fmri")
    found = None
    for sample in session:
        if sample.key == sample_id:
            found = sample
    if found is None:
        raise ValueError(f"Unknown sample_id {sample_id}.")
    result = reconstruct_fmri_patches(
        found.ids, session.static, found.times, sample_start_s=found.info["start_time_seconds"],
        n_frames=found.info["original_data_shape"]["fmri"][-1], token_info=session.info,
        weights_sha256=session.manifest["tokenizer"]["weights_sha256"], output_npz_path=output_npz_path,
    )
    return dict(result, session_id=session_id, sample_id=sample_id)
