"""Raw arrays -> tokenizer input (window-normalized canvas + observation mask), as in training.

The vendored training operators handle resampling, normalization and canvas assembly.
At the original rate, aligned continuous windows use exact sample indices. This avoids
discarding a final sample due to floating-point roundoff during interpolation.

Conventions the caller must respect (they are what the tokenizer was trained on):

* values are physical SI values: V for EEG / iEEG, T and T/m for MEG, M for fNIRS, counts per bin
  (or Hz) for spikes, dF/F for calcium; ``NaN`` (or ``valid=False``) marks a sample that was not
  observed. No filtering, re-referencing or detrending is applied by the training pipeline;
* time is continuous seconds from the first sample of ``data``; the window starts at
  ``window_start_s`` on that axis;
* the evaluation rate is the native rate clamped to the entry's supported range (EEG 128-1024 Hz):
  a 250 Hz recording is read at 250 Hz, not up-sampled to 256 Hz. Lower candidate rates are allowed
  (anti-aliased down-sampling), higher rates are not;
* every row of one recording window is normalized by its own mean and standard deviation (or root
  mean square), floored at 5 % of the median row statistic of its sensor group (and a unit floor).
  The floor and the group scale are taken over all rows of the window, also when the rows are split
  into several canvas blocks.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ._vendor.brainmu_core.meg_identity import elekta_position_slot
from ._vendor.brainmu_core.preprocessing import (antialias_min_samples, window_resample,
                                                 window_resample_counts)
from ._vendor.brainmu_core.sampling_policy import resolve_rate, source_rate_hz
from ._vendor.brainmu_core.statistics import compute_std_floor
from ._vendor.data import window_norm as wn
from ._vendor.data.channel_names import strip_chromophore
from ._vendor import _behavior_shim
from ._sampling import SAMPLING

# Pose-tracking confidence scores are excluded by default.
_LIKELIHOOD = "pose-tracking likelihood: a non-physical confidence score"
EXCLUDED_BEHAVIOR_VARIABLES = {name: _LIKELIHOOD for name in
                               ("jaw_likelihood", "nose_likelihood", "target_bodypart_likelihood", "tongue_likelihood")}

#: Sensor groups whose values are counts / rates / events (``signal_kind`` in the training records).
COUNT_GROUPS = {"spike_count": "count", "spike_rate": "rate", "event": "event"}
NONCONTINUOUS = {"count", "rate", "event"}


class PreprocessError(ValueError):
    """The arrays cannot be read the way the tokenizer was trained."""


@dataclass
class GroupSignal:
    """One sensor group of one recording, at its native rate.

    ``data``: ``[n_channels, n_samples]`` physical values (``NaN`` = not observed). ``name`` is the
    sensor group (``eeg``, ``ieeg``, ``ieeg_au``, ``mag``, ``grad_axial``, ``grad_planar``,
    ``hbo``, ``hbr``, ``spike_count``, ``spike_rate``, ``dff``, ``event``); its unit defaults to the
    entry's declared unit. ``positions`` names the canvas row of each channel (channels sharing a
    position share a row in different slots: MEG sensor triplets, fNIRS HbO/HbR pairs); by default
    every channel is its own row in the given order. ``slots`` overrides the slot of each channel.
    Spike groups pass ``bin_size_s`` (``fs`` is then ``1 / bin_size_s``).
    """

    name: str
    data: np.ndarray
    fs: float
    unit: str | None = None
    channel_names: Sequence[str] | None = None
    positions: Sequence[str] | None = None
    slots: Sequence[int] | None = None
    bin_size_s: float | None = None
    valid: np.ndarray | None = None
    signal_kind: str | None = None

    def kind(self) -> str:
        return self.signal_kind or COUNT_GROUPS.get(self.name, "dff" if self.name == "dff" else "continuous")


@dataclass
class Prepared:
    """One tokenizer observation (one canvas). ``input`` / ``mask`` go to the model; the rest is what
    is needed to restore physical values and to describe the window."""

    entry: str
    input: np.ndarray                 # float32 (in_channels, *canvas), zero where not observed
    mask: np.ndarray                  # bool, same shape
    rate_hz: float
    n_time: int
    window_start_s: float
    rows: list                        # row label of every used canvas row, in canvas order
    row_offset: int = 0
    total_rows: int = 0
    physical_scale: np.ndarray | None = None   # float64 (in_channels, rows, 1)
    physical_offset: np.ndarray | None = None
    physical_units: list | None = None
    window: dict = field(default_factory=dict)  # the six window statistics of window_norm_v1
    rate_resolution: dict | None = None
    extra: dict = field(default_factory=dict)

    def sample(self) -> dict:
        """The dictionary the vendored model expects (numpy arrays; converted by the caller)."""
        return dict(input=self.input, mask=self.mask)

    def to_physical(self, normalized: np.ndarray) -> np.ndarray:
        """Window-normalized values (decoder output) -> physical values, zero outside the mask.

        ``normalized`` has the canvas shape. The inverse is ``x * physical_scale + physical_offset``
        (rate rows read as counts per bin come back in Hz)."""
        x = np.asarray(normalized, np.float64)
        if self.physical_scale is None:
            raise PreprocessError("this observation carries no physical scale (fMRI is in standardized units)")
        out = x * self.physical_scale + self.physical_offset
        return np.where(self.mask, out, 0.0)


# --- grid entries (EEG, iEEG, MEG, fNIRS, spikes, calcium) -----------------------------------


def _slot_of(entry, group: GroupSignal, index: int, name: str | None) -> int:
    if group.slots is not None:
        slot = int(group.slots[index])
        if not 0 <= slot < entry.in_channels:
            raise PreprocessError(f"{entry.key}: slot {slot} outside 0..{entry.in_channels - 1}")
        return slot
    slots = [i for i, s in enumerate(entry.slots) if group.name in s.sensor_groups] if entry.slots else [0]
    if not slots:
        raise PreprocessError(f"{entry.key}: sensor group {group.name!r} has no slot")
    if len(slots) == 1:
        return slots[0]
    # Elekta planar gradiometer pairs (channel names ending in 2 / 3), as in training.
    if name is None or str(name)[-1] not in "23":
        raise PreprocessError(f"{entry.key}: ambiguous planar slot for channel {name!r}; pass slots=")
    return slots[int(str(name)[-1]) - 2]


def _mapping(entry, groups: Sequence[GroupSignal]):
    """Qualified rows in training order: groups in the given order, channels in group order."""
    mapping, positions, seen, meg_cells = [], [], set(), set()
    for group in groups:
        if group.name not in entry.accepts_groups:
            raise PreprocessError(f"{entry.key}: sensor group {group.name!r} not accepted; "
                                  f"allowed {sorted(entry.accepts_groups)}")
        data = np.asarray(group.data)
        if data.ndim != 2:
            raise PreprocessError(f"{entry.key}/{group.name}: data must be [channels, samples], got {data.shape}")
        n = data.shape[0]
        if group.kind() == "continuous" and n > data.shape[1]:
            warnings.warn(f"{entry.key}/{group.name}: {n} channels but only {data.shape[1]} samples; is the array "
                          "[samples, channels]? The tokenizer expects [channels, samples].", stacklevel=3)
        names = list(group.channel_names) if group.channel_names is not None else [str(i) for i in range(n)]
        if len(names) != n:
            raise PreprocessError(f"{entry.key}/{group.name}: {len(names)} channel names for {n} rows")
        for i in range(n):
            slot = _slot_of(entry, group, i, names[i])
            if group.positions is not None:
                pos = str(group.positions[i])
            elif entry.key == "human/meg" and elekta_position_slot(names[i]) is not None:
                pos, meg_slot = elekta_position_slot(names[i])
                if group.slots is None and meg_slot != slot:
                    raise PreprocessError(f"{names[i]}: Elekta slot {meg_slot} differs from group slot {slot}")
            elif entry.key == "human/fnirs":
                # Pair HbO and HbR by position after removing the chromophore marker.
                pos = strip_chromophore(str(names[i]))
            else:
                # Single-slot entries: one row per channel. Other multi-slot entries (calcium dF/F + events):
                # channels with the same name share a row unless positions= is given.
                pos = names[i]
            if entry.key == "human/meg":
                if (pos, slot) in meg_cells:
                    raise PreprocessError(f"duplicate MEG position/slot {(pos, slot)}")
                meg_cells.add((pos, slot))
            if pos not in seen:
                positions.append(pos)
                seen.add(pos)
            mapping.append((group, i, slot, pos))
    if not mapping:
        raise PreprocessError(f"{entry.key}: no rows")
    return mapping, positions


def native_sample_index(start_s, hz):
    """Return the native sample index if the clock conversion is exact to four ULPs."""
    first = start_s * hz
    index = round(first)
    return index if abs(first - index) <= 4 * np.spacing(max(1., abs(first))) else None


def _window_values(group: GroupSignal, values, mode, *, hz, start, n, pseudo_time=False, source_hz=None):
    """Source rows -> window grid in the normalization domain (training ``_window_values``)."""
    converted = False
    kind = group.kind()
    if pseudo_time:
        res = window_resample(values, source_hz=source_hz, target_hz=source_hz,
                              t_start_s=round(start * source_hz) / source_hz, n_out=n, mode="none")
    elif mode == "count_conserve":
        if kind == "rate":
            values = values * group.bin_size_s
            converted = True
        res = window_resample_counts(values, src_bin_size_s=group.bin_size_s or 1 / group.fs,
                                     target_hz=hz, t_start_s=start, n_out=n)
    else:
        # At native rate all positions are integral when the first one is.
        index = native_sample_index(start, hz) if group.fs == hz else None
        if index is not None and 0 <= index < values.shape[1]:
            raw = values[:, index:index + n].astype(np.float64)
            size = raw.shape[1]
            if size < n:
                raw = np.pad(raw, ((0, 0), (0, n - size)))
            return raw, np.arange(n) < size, False
        res = window_resample(values, source_hz=group.fs, target_hz=hz, t_start_s=start, n_out=n, mode=mode)
    return np.asarray(res.values, np.float64), np.asarray(res.time_mask, bool), converted


def _grid_mode(entry, slot, pseudo_time=False):
    return "none" if pseudo_time else (entry.slots[slot].resample if entry.slots else entry.resample)


def _group_values(group: GroupSignal, rows):
    # Training records store float32 physical values (unit scaling in float64, then cast to float32).
    data = np.asarray(group.data, np.float32)
    values = data[rows]
    if group.valid is not None:
        valid = np.asarray(group.valid, bool)[rows]
        if valid.shape != values.shape:
            raise PreprocessError(f"{group.name}: valid mask shape {valid.shape} != data {values.shape}")
        values = np.where(valid, values, np.nan).astype(values.dtype, copy=False)
    return values


def _slot_stats(entry, slot, xs, vs, pseudo_time=False):
    spec = entry.window_norm_of(slot)
    if spec is None:
        raise PreprocessError(f"{entry.key}: grid rows require window_norm_v1")
    if pseudo_time:
        # Static response window: no time axis, never centered; the row scale is the group rms.
        mean, _, _, row_valid = wn.window_row_stats(xs, vs, center=False, min_count=1)
        return False, mean, np.zeros(len(xs)), row_valid
    mean, statistic, _, row_valid = wn.window_row_stats(xs, vs, center=spec.center)
    return spec.center, mean, statistic, row_valid


def _group_norm(statistic, row_valid, xs, vs, *, unit, pseudo_time):
    """``(group_scale, floor, static_rms)`` of one sensor group x slot population."""
    if pseudo_time:
        rms = wn.static_group_rms(xs, vs)
        group, floor = wn.static_group_norm(rms, unit=unit)
        return group, floor, rms
    group, floor = wn.window_group_norm(statistic, row_valid, unit=unit)
    return group, floor, None


def _population(entry, mapping, *, hz, start, n, pseudo_time=False, source_hz=None):
    """Floor / group scale per (sensor group, slot) over every row of the window."""
    grouped: dict[str, list] = {}
    for item in mapping:
        grouped.setdefault(id(item[0]), []).append(item)
    out = {}
    for items in grouped.values():
        group = items[0][0]
        mode = _grid_mode(entry, items[0][2], pseudo_time)
        values = _group_values(group, [it[1] for it in items])
        x, time_mask, converted = _window_values(group, values, mode, hz=hz, start=start, n=n,
                                                 pseudo_time=pseudo_time, source_hz=source_hz)
        for slot in sorted({it[2] for it in items}):
            k = [i for i, it in enumerate(items) if it[2] == slot]
            xs = x[k]
            vs = time_mask[None, :] & np.isfinite(xs)
            _, _, statistic, row_valid = _slot_stats(entry, slot, xs, vs, pseudo_time)
            unit = "count" if converted else (group.unit or entry.accepts_groups[group.name])
            group_scale, floor, static_rms = _group_norm(statistic, row_valid, xs, vs, unit=unit,
                                                         pseudo_time=pseudo_time)
            out[(id(group), slot)] = (group_scale, floor, len(k), static_rms, converted)
    return out


def full_window_tokens(entry) -> int:
    """Token budget for a full canvas."""
    return math.prod(c // p for c, p in zip(entry.canvas, entry.patch))


def window_length(entry, *, n_rows: int, rate_hz: float, max_tokens: int | None = None) -> int:
    """Longest window in samples: the whole canvas width (the full window), as used in training --
    their training window budget is the whole canvas, so the token count never shortens the window. fNIRS windows are
    30 s. ``max_tokens``: the window budget of an asset trained with shorter windows (``Tokenizer.window_tokens``
    passes it; none of this package's assets needs it); default the whole canvas. For a shorter window give
    ``n_time`` to ``prepare`` / ``prepare_grid``."""
    window_rows = min(n_rows, entry.canvas[0])
    row_cells = math.ceil(window_rows / entry.patch[0])
    budget = full_window_tokens(entry) if max_tokens is None else int(max_tokens)
    high = min(entry.canvas[-1], budget // row_cells * entry.patch[-1])
    if entry.key.endswith("fnirs"):
        return min(high, math.ceil(SAMPLING["fnirs_window_s"] * rate_hz / entry.patch[-1]) * entry.patch[-1])
    return high


def rate_resolution(entry, groups: Sequence[GroupSignal], *, pseudo_time: bool = False) -> dict:
    """Native-rate policy of training (``resolve_rate``) for this set of groups."""
    source_rates = {g.name: source_rate_hz(fs_nominal=g.fs, bin_size_s=g.bin_size_s) for g in groups}
    count_rates = [source_rates[g.name] for g in groups if g.kind() in NONCONTINUOUS]
    rate = resolve_rate(entry, source_hz=min(source_rates.values()), pseudo_time=pseudo_time,
                        count_source_hz=min(count_rates) if count_rates else None,
                        has_count_source=bool(count_rates))
    rate["source_rates_hz"] = source_rates
    return rate


def _check_fnirs_rows(mapping):
    """human/fnirs: a source-detector pair holds HbO and HbR on one row (two slots), as in training. When both
    groups are given but some rows hold only one of them, the channel names did not pair up (different pair names in
    the two groups, or chromophore markers the stripping rule does not know): warn, those rows fill one slot of two."""
    groups_of = {}
    for item in mapping:
        groups_of.setdefault(item[3], set()).add(item[0].name)
    given = {item[0].name for item in mapping}
    single = sorted(pos for pos, g in groups_of.items() if len(g) == 1)
    if len(given) > 1 and single:
        warnings.warn(
            f"human/fnirs: {len(single)} of {len(groups_of)} rows hold only one of HbO / HbR (e.g. {single[:4]}). The "
            "tokenizer was trained with both chromophores of a source-detector pair on one row; give the two groups the "
            "same pair names (chromophore markers such as ' hbo' / '_HbR' are stripped) or pass positions=.", stacklevel=3)


def prepare_grid(entry, groups: GroupSignal | Sequence[GroupSignal], *, rate_hz: float | None = None,
                 window_start_s: float = 0.0, n_time: int | None = None,
                 static_response: int | None = None, max_tokens: int | None = None) -> list[Prepared]:
    """All canvas row blocks of one temporal window of one recording.

    ``entry``: the model's entry object (``Tokenizer.entry(key)``). Returns one :class:`Prepared` per
    block of ``canvas[0]`` rows (EEG: 256 rows); every block describes the same window and shares the
    window's floors and group scales.

    ``static_response=i``: the columns of ``data`` are independent stimulus responses (trial-averaged
    calcium responses, one column per stimulus), not time; column ``i`` is read as a one-column
    window, never centered, every row scaled by the group root mean square (training ``pseudo_time``).

    ``n_time``: window length in samples (default and at most ``window_length``: the whole canvas width, the full
    window of training). ``max_tokens``: the window budget of an asset trained with shorter windows (see
    ``window_length``).
    """
    pseudo_time = static_response is not None
    if isinstance(groups, GroupSignal):
        groups = [groups]
    if entry.layout != "grid_2d" or entry.key == "behavior/continuous":
        raise PreprocessError(f"{entry.key}: use prepare_behavior / prepare_volume")
    mapping, positions = _mapping(entry, groups)
    if entry.key == "human/fnirs":
        _check_fnirs_rows(mapping)
    rate = rate_resolution(entry, groups, pseudo_time=pseudo_time)
    hz = float(rate["effective_native_hz"]) if rate_hz is None else float(rate_hz)
    if not any(abs(hz - c) <= 1e-9 * max(1., c) for c in rate["candidates_hz"]):
        raise PreprocessError(f"{entry.key}: rate {hz} Hz is not a training candidate {rate['candidates_hz']} "
                              f"(native rate clamped to {list(entry.supported_rate_hz)}; no up-sampling)")
    source_hz = min(rate["source_rates_hz"].values())
    if hz < source_hz * (1 - 1e-9) and not pseudo_time:
        continuous = [np.asarray(g.data).shape[1] for g in groups if g.kind() not in NONCONTINUOUS]
        if continuous and min(continuous) < antialias_min_samples():
            raise PreprocessError(f"{entry.key}: record shorter than {antialias_min_samples()} samples "
                                  "cannot be anti-aliased; read it at its native rate")
    rate["selected_rate_hz"] = hz
    high = window_length(entry, n_rows=len(positions), rate_hz=hz, max_tokens=max_tokens)
    if pseudo_time:
        frames = min(np.asarray(g.data).shape[1] for g in groups)
        if not 0 <= int(static_response) < frames:
            raise PreprocessError(f"static response {static_response} outside 0..{frames - 1}")
        n, start = 1, int(static_response) / hz
    else:
        n = high if n_time is None else int(n_time)
        start = float(window_start_s)
    if not 0 < n <= high:
        raise PreprocessError(f"{entry.key}: n_time {n} outside 1..{high} at {hz} Hz for {len(positions)} rows")
    population = _population(entry, mapping, hz=hz, start=start, n=n, pseudo_time=pseudo_time, source_hz=source_hz)
    blocks = []
    for offset in range(0, len(positions), entry.canvas[0]):
        blocks.append(_grid_block(entry, mapping, positions, offset, population, hz=hz, start=start, n=n,
                                  rate=rate, pseudo_time=pseudo_time, source_hz=source_hz))
    return blocks


def _grid_block(entry, mapping, positions, offset, population, *, hz, start, n, rate, pseudo_time=False,
                source_hz=None):
    block_positions = positions[offset:offset + entry.canvas[0]]
    dest = {p: i for i, p in enumerate(block_positions)}
    target = np.zeros((entry.in_channels, *entry.canvas), np.float32)
    mask = np.zeros_like(target, dtype=bool)
    physical_scale = np.ones((entry.in_channels, entry.canvas[0], 1), np.float64)
    physical_offset = np.zeros_like(physical_scale)
    physical_units = [["absent"] * entry.canvas[0] for _ in range(entry.in_channels)]
    window = dict(window_mean=np.zeros((entry.in_channels, entry.canvas[0], 1), np.float32),
                  window_row_std=np.zeros((entry.in_channels, entry.canvas[0], 1), np.float32),
                  window_scale=np.ones((entry.in_channels, entry.canvas[0], 1), np.float32),
                  window_row_valid=np.zeros((entry.in_channels, entry.canvas[0]), bool),
                  window_group_scale=np.ones((entry.in_channels, 1, 1), np.float32),
                  window_group_floor=np.zeros((entry.in_channels, 1, 1), np.float32))
    grouped: dict[int, list] = {}
    for item in mapping:
        if item[3] in dest:
            grouped.setdefault(id(item[0]), []).append(item)
    for items in grouped.values():
        group = items[0][0]
        mode = _grid_mode(entry, items[0][2], pseudo_time)
        values = _group_values(group, [it[1] for it in items])
        x, time_mask, converted = _window_values(group, values, mode, hz=hz, start=start, n=n,
                                                 pseudo_time=pseudo_time, source_hz=source_hz)
        report = hz if converted else 1.
        unit = group.unit or entry.accepts_groups[group.name]
        for slot in sorted({it[2] for it in items}):
            k = [i for i, it in enumerate(items) if it[2] == slot]
            xs = x[k]
            vs = time_mask[None, :] & np.isfinite(xs)
            center, mean, statistic, row_valid = _slot_stats(entry, slot, xs, vs, pseudo_time)
            group_scale, floor, _, static_rms, _ = population[(id(group), slot)]
            if static_rms is not None:
                statistic = np.where(row_valid, static_rms, 0.)
            scale = np.maximum(statistic, floor)
            xn = (xs - mean[:, None]) / scale[:, None] if center else xs / scale[:, None]
            for j, i in enumerate(k):
                d = dest[items[i][3]]
                v = vs[j] & np.isfinite(xn[j])
                target[slot, d, :n] = np.where(v, xn[j], 0)
                mask[slot, d, :n] = v
                physical_scale[slot, d, 0] = scale[j] * report
                physical_offset[slot, d, 0] = mean[j] * report if center else 0.
                physical_units[slot][d] = unit
                window['window_mean'][slot, d, 0] = mean[j] * report
                window['window_row_std'][slot, d, 0] = statistic[j] * report
                window['window_scale'][slot, d, 0] = scale[j] * report
                window['window_row_valid'][slot, d] = row_valid[j]
    best = {}
    for (gid, slot), (group_scale, floor, n_rows, _, converted) in population.items():
        if slot not in best or n_rows > best[slot][0]:
            factor = hz if converted else 1.
            best[slot] = (n_rows, group_scale * factor, floor * factor)
    for slot, (_, group_scale, floor) in best.items():
        window['window_group_scale'][slot, 0, 0] = group_scale
        window['window_group_floor'][slot, 0, 0] = floor
    if not mask.any():
        raise PreprocessError(f"{entry.key}: empty observation in rows {offset}..{offset + len(block_positions)}")
    return Prepared(entry=entry.key, input=target, mask=mask, rate_hz=hz, n_time=n, window_start_s=start,
                    rows=list(block_positions), row_offset=offset, total_rows=len(positions),
                    physical_scale=physical_scale, physical_offset=physical_offset, physical_units=physical_units,
                    window=window, rate_resolution=dict(rate),
                    extra=dict(static_response=int(round(start * hz))) if pseudo_time else {})


# --- Behavior (one variable, native rate, one row of 7,680 samples) ---------------------------


def prepare_behavior(entry, variable: str, data: np.ndarray, *, fs: float | None = None,
                     timestamps: np.ndarray | None = None, unit: str = "au", start_sample: int = 0,
                     n_time: int | None = None, allow_excluded: bool = False) -> Prepared:
    """One Behavior window: ``data`` is one variable (1-D) at its native rate, in its source unit.

    The normalization (``center_scale``, ``robust_center_scale``, ``fixed_range``) is the variable's
    entry in the training vocabulary (``behavior_variables.json``); ``fixed_range`` variables use their
    declared physical range, so the unit must be the declared one (SpO2 in %, not a fraction).
    The rate is ``1 / median(diff(timestamps))`` when timestamps are given, else ``fs``; Behavior
    is never resampled.
    """
    if entry.key != "behavior/continuous":
        raise PreprocessError("prepare_behavior is for behavior/continuous")
    if variable in EXCLUDED_BEHAVIOR_VARIABLES and not allow_excluded:
        raise PreprocessError(f"Behavior variable {variable!r} is excluded from the delivered Behavior tokens "
                              f"({EXCLUDED_BEHAVIOR_VARIABLES[variable]}); pass allow_excluded=True to encode it anyway")
    policy = _behavior_shim.variable(variable)
    if not policy["include"]:
        raise PreprocessError(f"Behavior variable {variable!r} is not admitted to the Behavior tokens")
    x = np.asarray(data)
    if x.ndim != 1:
        raise PreprocessError(f"Behavior data must be one variable (1-D), got {x.shape}")
    if timestamps is not None:
        ts = np.asarray(timestamps, np.float64)
        if ts.shape != x.shape or not (np.isfinite(ts).all() and (np.diff(ts) > 0).all()):
            raise PreprocessError("Behavior timestamps must be finite, strictly increasing, one per sample")
        hz = 1 / np.median(np.diff(ts))
    elif fs is not None:
        hz = float(fs)
    else:
        raise PreprocessError("give fs or timestamps")
    n = entry.canvas[-1] if n_time is None else int(n_time)
    if not 0 < n <= entry.canvas[-1]:
        raise PreprocessError(f"Behavior n_time {n} outside 1..{entry.canvas[-1]}")
    start = int(start_sample)
    if not 0 <= start < len(x):
        raise PreprocessError("start_sample outside the record")
    y = x[start:start + n].astype(np.float32)
    valid = np.isfinite(y)
    spec = entry.window_norm_of(0)
    if entry.window_norm.per_variable_override:
        normalize = policy["normalize"]
        if normalize not in wn.BEHAVIOR_NORMALIZES:
            raise PreprocessError(f"Behavior variable {variable} has no window normalization {normalize!r}")
    else:
        normalize = "center_scale" if spec.center else "scale_only"
    if normalize == "robust_center_scale":
        mean, median, statistic, _, row_valid = wn.window_row_robust_stats(y[None], valid[None])
        offset = float(median[0])
        group, floor = wn.window_group_norm(statistic, row_valid, unit=unit, behavior=True)
        floor = max(floor, wn.behavior_abs_floor(unit))
        _, std, _, _ = wn.window_row_stats(y[None], valid[None], center=True)
        scale = max(float(statistic[0]), wn.ROBUST_STD_FRACTION * float(std[0]), floor)
    elif normalize == "fixed_range":
        lo, hi = policy["range"]
        mean, _, _, row_valid = wn.window_row_stats(y[None], valid[None], center=True)
        offset, scale = (hi + lo) / 2, (hi - lo) / 2
        statistic, group, floor = np.array([scale]), scale, 0.
    else:
        center = normalize == "center_scale"
        mean, statistic, _, row_valid = wn.window_row_stats(y[None], valid[None], center=center)
        group, floor = wn.window_group_norm(statistic, row_valid, unit=unit, behavior=True)
        floor = max(floor, wn.behavior_abs_floor(unit))
        scale = max(float(statistic[0]), floor)
        offset = float(mean[0]) if center else 0.
    mean = float(mean[0])
    y = (np.asarray(y, np.float64) - offset) / scale
    target = np.zeros((1, *entry.canvas), np.float32)
    mask = np.zeros_like(target, dtype=bool)
    valid &= np.isfinite(y)
    target[0, 0, :len(y)] = np.where(valid, y, 0)
    mask[0, 0, :len(y)] = valid
    if not mask.any():
        raise PreprocessError(f"Behavior {variable}: no finite observation in the window")
    window = dict(window_mean=np.full((1, entry.canvas[0], 1), mean, np.float32),
                  window_row_std=np.full((1, entry.canvas[0], 1), statistic[0], np.float32),
                  window_scale=np.full((1, entry.canvas[0], 1), scale, np.float32),
                  window_row_valid=np.full((1, entry.canvas[0]), bool(row_valid[0])),
                  window_group_scale=np.full((1, 1, 1), group, np.float32),
                  window_group_floor=np.full((1, 1, 1), floor, np.float32))
    return Prepared(entry=entry.key, input=target, mask=mask, rate_hz=float(hz), n_time=n,
                    window_start_s=start / float(hz), rows=[variable], total_rows=1,
                    physical_scale=np.array([[[scale]]], np.float64), physical_offset=np.array([[[offset]]], np.float64),
                    physical_units=[[unit]], window=window,
                    rate_resolution={**resolve_rate(entry, source_hz=hz), 'selected_rate_hz': float(hz)},
                    extra=dict(variable=variable, normalize=normalize, start_sample=start))


# --- fMRI (template-space volumes, native TR) ------------------------------------------------


@dataclass
class VolumeStatistics:
    """Per-voxel statistics of one complete run."""

    mean_volume: np.ndarray
    std_volume: np.ndarray
    brain_mask: np.ndarray
    std_floor: float
    global_mean: float
    global_std: float


def volume_statistics(run: np.ndarray, template_mask: np.ndarray, *, absmax: np.ndarray | None = None) -> VolumeStatistics:
    """Run statistics with the training formulas.

    ``run``: ``[T, X, Y, Z]`` in the template grid of the training data (human: MNI 2 mm, 97x115x97;
    monkey: MEBRAIN 1 mm, 102^3; RAS). ``brain_mask = template & |absmax| > 1e-3 max|absmax| & finite``.
    """
    x = np.asarray(run, np.float64)
    if x.ndim != 4:
        raise PreprocessError(f"fMRI run must be [T, X, Y, Z], got {x.shape}")
    tmask = np.asarray(template_mask, bool)
    if tmask.shape != x.shape[1:]:
        raise PreprocessError(f"template mask {tmask.shape} does not match the run grid {x.shape[1:]}")
    mean = x.mean(0)
    std = x.std(0)
    peak = np.abs(x).max(0) if absmax is None else np.abs(np.asarray(absmax, np.float64))
    threshold = 1e-3 * float(peak[tmask].max()) if tmask.any() else np.inf
    mask = tmask & (peak > threshold) & np.isfinite(mean) & np.isfinite(std)
    if not mask.any():
        raise PreprocessError("empty fMRI brain mask")
    mean = np.where(mask, mean, 0.)
    std = np.where(mask, np.maximum(std, 0.), 0.)
    m, s = mean[mask], std[mask]
    gmean = float(m.mean())
    gstd = float(np.sqrt(np.mean(s * s + (m - gmean) ** 2)))
    return VolumeStatistics(mean_volume=mean, std_volume=std, brain_mask=mask,
                            std_floor=compute_std_floor(s, unit="au"), global_mean=gmean, global_std=gstd)


def _placement(mask, canvas):
    coords = np.where(mask)
    source_slices, dest_slices = [], []
    for a, capacity in enumerate(canvas):
        size = mask.shape[a]
        lo, hi = int(coords[a].min()), int(coords[a].max()) + 1
        if hi - lo > capacity:
            raise PreprocessError(f"brain extent {hi - lo} exceeds canvas {capacity}")
        if size >= capacity:
            first, last = max(0, hi - capacity), min(lo, size - capacity)
            begin = max(first, min(last, (size - capacity) // 2))
            source_slices.append(slice(begin, begin + capacity)); dest_slices.append(slice(0, capacity))
        else:
            pad = (capacity - size) // 2
            source_slices.append(slice(None)); dest_slices.append(slice(pad, pad + size))
    return tuple(source_slices), tuple(dest_slices)


def prepare_volume(entry, stats: VolumeStatistics, *, frames: np.ndarray | None = None, tr_s: float,
                   voxel_size_mm=None) -> Prepared:
    """fMRI observation. Dynamic: ``frames`` = 2 consecutive frames ``[2, X, Y, Z]`` standardized by
    the run statistics. Static: the two maps (mean map, log sigma map) of the run statistics."""
    if entry.layout != "volume_4d":
        raise PreprocessError(f"{entry.key} is not an fMRI entry")
    mask = np.asarray(stats.brain_mask, bool)
    if entry.representation == "dynamic":
        if frames is None:
            raise PreprocessError("dynamic fMRI needs frames")
        x = np.asarray(frames)
        if x.ndim != 4 or not 0 < x.shape[0] <= entry.canvas[0]:
            raise PreprocessError(f"dynamic fMRI frames must be [<= {entry.canvas[0]}, X, Y, Z], got {x.shape}")
        # The training statistics files store std_floor as a float64 0-d array, so training divides in float64 and
        # casts to float32 at the end; a Python-float floor would keep float32 frames in float32 and round
        # differently in the last bit.
        x = (x - stats.mean_volume) / np.maximum(stats.std_volume, np.asarray(stats.std_floor, np.float64))
        x = x[None]
    else:
        mean, std = stats.mean_volume, stats.std_volume
        floor = compute_std_floor(std[mask], unit="au"); median = max(float(np.median(std[mask])), floor)
        x = np.stack([(mean - float(stats.global_mean)) / max(float(stats.global_std), 1e-6),
                      np.clip(np.log(np.maximum(std, floor) / median), -3, 3)])[:, None]
    x = np.asarray(x, np.float32)
    target = np.zeros((entry.in_channels, *entry.canvas), np.float32)
    valid = np.zeros_like(target, dtype=bool)
    src, dst = _placement(mask, entry.canvas[1:])
    foreground = mask[src]
    x = x[(slice(None), slice(None), *src)]
    if entry.representation == "static":
        for c in range(x.shape[0]):
            x[c, :, ~foreground] = float(x[c, :, foreground].min())
    else:
        x *= foreground[None, None]
    target[(slice(None), slice(0, x.shape[1]), *dst)] = x
    valid[(slice(None), slice(0, x.shape[1]), *dst)] = foreground[None, None]
    return Prepared(entry=entry.key, input=target, mask=valid, rate_hz=1. / tr_s, n_time=x.shape[1],
                    window_start_s=0.0, rows=[], total_rows=0,
                    rate_resolution={**resolve_rate(entry, source_hz=1. / tr_s), 'selected_rate_hz': 1. / tr_s,
                                     'native_tr_s': tr_s},
                    extra=dict(volume_placement=dict(source=[(v.start, v.stop) for v in src],
                                                     destination=[(v.start, v.stop) for v in dst]),
                               voxel_size_mm=voxel_size_mm))
