"""Prepare physical recordings for the tokenizer and retain the inverse transforms.

Continuous signals use native sampling rates within each input's range. Binned
events conserve counts. All row blocks from one window share the same scale
floor, so the normalization of a channel is independent of the block size.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from . import _normalization as wn
from ._channels import elekta_position_slot, strip_chromophore
from ._normalization import compute_std_floor
from ._resampling import (
    antialias_min_samples,
    resolve_rate,
    source_rate_hz,
    window_resample,
    window_resample_counts,
)
from ._validation import PreprocessError
from .registry import Entry, _behavior_config
from .registry import variable as variable_policy

# These variables describe tracking confidence rather than physical movement.
EXCLUDED_BEHAVIOR_VARIABLES = frozenset(
    ("jaw_likelihood", "nose_likelihood", "target_bodypart_likelihood", "tongue_likelihood")
)


def behavior_variables() -> tuple[str, ...]:
    """Names accepted by the behavior tokenizer with default preprocessing."""
    return tuple(
        sorted(
            name
            for name, policy in _behavior_config()["variables"].items()
            if policy["include"] and name not in EXCLUDED_BEHAVIOR_VARIABLES
        )
    )


COUNT_GROUPS = {"spike_count": "count", "spike_rate": "rate", "event": "event"}
NONCONTINUOUS = {"count", "rate", "event"}


@dataclass
class GroupSignal:
    """A group of related channels at their native sampling rate.

    Supply a sensor group name and physical measurements shaped
    [channels, samples]. Mark gaps with NaN or a Boolean validity mask.
    The unit defaults to the one defined by the input. Channels with a
    shared position occupy the same row in different component slots.
    Provide slots explicitly to override the channel naming convention.
    For binned spikes, fs equals the reciprocal of bin_size_s.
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

    def kind(self) -> str:
        return COUNT_GROUPS.get(self.name, "dff" if self.name == "dff" else "continuous")


@dataclass
class Prepared:
    """A normalized window with its observation mask and inverse transform.

    The first axis indexes measurement components. The remaining axes follow
    the input geometry. Rows beyond the recorded interval are padding.
    """

    entry: str
    input: np.ndarray  # float32 [components, *canvas]
    mask: np.ndarray  # bool, same shape
    rate_hz: float
    n_time: int
    window_start_s: float
    rows: list  # row label of every used canvas row, in canvas order
    row_offset: int = 0
    total_rows: int = 0
    physical_scale: np.ndarray | None = None  # float64 (in_channels, rows, 1)
    physical_offset: np.ndarray | None = None
    physical_units: list | None = None
    window: dict = field(default_factory=dict)  # per-row statistics and component scales
    rate_resolution: dict | None = None
    extra: dict = field(default_factory=dict)

    def sample(self) -> dict:
        """Return the normalized array and observation mask."""
        return dict(input=self.input, mask=self.mask)

    def to_physical(self, normalized: np.ndarray) -> np.ndarray:
        """Undo window normalization and set unobserved cells to zero.

        For binned rates the result is in Hz. Volumes use a separate run-level
        normalization and are returned in standardized units by the decoder.
        """
        x = np.asarray(normalized, np.float64)
        if x.shape != self.mask.shape:
            raise PreprocessError(
                f"Expected a full reconstruction of shape {self.mask.shape}, received {x.shape}"
            )
        if self.physical_scale is None:
            raise PreprocessError(
                "this observation carries no physical scale (fMRI is in standardized units)"
            )
        out = x * self.physical_scale + self.physical_offset
        return np.where(self.mask, out, 0.0)


# Sensor grids


def _slot_of(entry: Entry, group: GroupSignal, index: int, name: str | None) -> int:
    if group.slots is not None:
        slot = int(group.slots[index])
        if slot != group.slots[index]:
            raise PreprocessError("Component indices must be integers")
        if not 0 <= slot < entry.in_channels:
            raise PreprocessError(f"{entry.key}: slot {slot} outside 0..{entry.in_channels - 1}")
        if entry.slots and group.name not in entry.slots[slot].sensor_groups:
            raise PreprocessError(f"{group.name} cannot occupy component {slot} of {entry.key}")
        return slot
    slots = (
        [i for i, s in enumerate(entry.slots) if group.name in s.sensor_groups]
        if entry.slots
        else [0]
    )
    if not slots:
        raise PreprocessError(f"{entry.key}: sensor group {group.name!r} has no slot")
    if len(slots) == 1:
        return slots[0]
    # Elekta planar gradiometers end in 2 or 3.
    suffix = str(name).strip()[-1:]
    if suffix not in ("2", "3"):
        raise PreprocessError(
            f"{entry.key}: ambiguous planar slot for channel {name!r}. Specify the component indices with slots"
        )
    return slots[int(suffix) - 2]


def _mapping(entry: Entry, groups: Sequence[GroupSignal]):
    """Assign rows in the order that each sensor position first appears."""
    mapping, positions, seen, cells = [], [], set(), set()
    for group in groups:
        if group.name not in entry.accepts_groups:
            raise PreprocessError(
                f"{entry.key}: sensor group {group.name!r} not accepted. "
                f"allowed {sorted(entry.accepts_groups)}"
            )
        data = np.asarray(group.data)
        if data.ndim != 2:
            raise PreprocessError(
                f"{entry.key}/{group.name}: data must be [channels, samples], got {data.shape}"
            )
        n = data.shape[0]
        if not n or not data.shape[1]:
            raise PreprocessError(f"{entry.key} requires at least one channel and sample")
        if group.fs is None or not np.isfinite(group.fs) or group.fs <= 0:
            raise PreprocessError(f"{group.name} requires a positive sampling frequency in Hz")
        if group.bin_size_s is not None and (
            not np.isfinite(group.bin_size_s) or group.bin_size_s <= 0
        ):
            raise PreprocessError("bin_size_s must be finite and positive")
        if group.bin_size_s is not None:
            if group.kind() not in NONCONTINUOUS:
                raise PreprocessError("Use bin_size_s only for binned spikes and events")
            if not np.isclose(group.fs * group.bin_size_s, 1, rtol=1e-6):
                raise PreprocessError("The sampling frequency must equal 1 / bin_size_s")
        if group.valid is not None and np.shape(group.valid) != data.shape:
            raise PreprocessError(f"{group.name} needs a validity mask of shape {data.shape}")
        for label, names in (("positions", group.positions), ("slots", group.slots)):
            if names is not None and len(names) != n:
                raise PreprocessError(f"Expected {n} {label}, received {len(names)}")
        if group.kind() == "continuous" and n > data.shape[1]:
            warnings.warn(
                f"{entry.key}/{group.name}: {n} channels but only {data.shape[1]} samples. Is the array "
                "[samples, channels]? The tokenizer expects [channels, samples].",
                stacklevel=3,
            )
        names = (
            list(group.channel_names)
            if group.channel_names is not None
            else [str(i) for i in range(n)]
        )
        if len(names) != n:
            raise PreprocessError(
                f"{entry.key}/{group.name}: {len(names)} channel names for {n} rows"
            )
        for i in range(n):
            slot = _slot_of(entry, group, i, names[i])
            if group.positions is not None:
                pos = str(group.positions[i])
            elif entry.key == "human/meg" and elekta_position_slot(names[i]) is not None:
                pos, meg_slot = elekta_position_slot(names[i])
                if group.slots is None and meg_slot != slot:
                    raise PreprocessError(
                        f"{names[i]}: Elekta slot {meg_slot} differs from group slot {slot}"
                    )
            elif entry.key == "human/fnirs":
                # Pair HbO and HbR from the same source and detector.
                pos = strip_chromophore(str(names[i]))
            else:
                # Matching channel names share a row across components.
                pos = names[i]
            if (pos, slot) in cells:
                raise PreprocessError(
                    f"{entry.key} has duplicate position {pos!r} in component {slot}"
                )
            cells.add((pos, slot))
            if pos not in seen:
                positions.append(pos)
                seen.add(pos)
            mapping.append((group, i, slot, pos))
    if not mapping:
        raise PreprocessError(f"{entry.key}: no rows")
    return mapping, positions


def _window_values(
    group: GroupSignal, values, mode, *, hz, start, n, pseudo_time=False, source_hz=None
):
    """Resample physical measurements into the domain used for normalization."""
    converted = False
    kind = group.kind()
    if pseudo_time:
        res = window_resample(
            values,
            source_hz=source_hz,
            target_hz=source_hz,
            t_start_s=round(start * source_hz) / source_hz,
            n_out=n,
            mode="none",
        )
    elif mode == "count_conserve":
        if kind == "rate":
            values = values * (group.bin_size_s or 1 / group.fs)
            converted = True
        res = window_resample_counts(
            values,
            src_bin_size_s=group.bin_size_s or 1 / group.fs,
            target_hz=hz,
            t_start_s=start,
            n_out=n,
        )
    else:
        res = window_resample(
            values, source_hz=group.fs, target_hz=hz, t_start_s=start, n_out=n, mode=mode
        )
    return np.asarray(res.values, np.float64), np.asarray(res.time_mask, bool), converted


def _grid_mode(entry, slot, pseudo_time=False):
    return (
        "none" if pseudo_time else (entry.slots[slot].resample if entry.slots else entry.resample)
    )


def _group_values(group: GroupSignal, rows):
    # Match the FP32 input representation before resampling.
    data = np.asarray(group.data, np.float32)
    values = data[rows]
    if group.valid is not None:
        valid = np.asarray(group.valid, bool)[rows]
        if valid.shape != values.shape:
            raise PreprocessError(
                f"{group.name}: valid mask shape {valid.shape} != data {values.shape}"
            )
        values = np.where(valid, values, np.nan).astype(values.dtype, copy=False)
    return values


def _slot_stats(entry, slot, xs, vs, pseudo_time=False):
    center = entry.slot_spec(slot).normalize == "center_scale"
    if pseudo_time:
        # One stimulus column uses the group RMS as its scale with no centering.
        mean, _, _, row_valid = wn.window_row_stats(xs, vs, center=False, min_count=1)
        return False, mean, np.zeros(len(xs)), row_valid
    mean, statistic, _, row_valid = wn.window_row_stats(xs, vs, center=center)
    return center, mean, statistic, row_valid


def _group_norm(statistic, row_valid, xs, vs, *, unit, pseudo_time):
    """Return the group scale, scale floor and optional static RMS."""
    if pseudo_time:
        rms = wn.static_group_rms(xs, vs)
        group, floor = wn.static_group_norm(rms, unit=unit)
        return group, floor, rms
    group, floor = wn.window_group_norm(statistic, row_valid, unit=unit)
    return group, floor, None


def _population(entry, mapping, *, hz, start, n, pseudo_time=False, source_hz=None):
    """Compute scale floors across all rows before splitting into blocks."""
    grouped: dict[int, list] = {}
    for item in mapping:
        grouped.setdefault(id(item[0]), []).append(item)
    out = {}
    for items in grouped.values():
        group = items[0][0]
        mode = _grid_mode(entry, items[0][2], pseudo_time)
        values = _group_values(group, [it[1] for it in items])
        x, time_mask, converted = _window_values(
            group,
            values,
            mode,
            hz=hz,
            start=start,
            n=n,
            pseudo_time=pseudo_time,
            source_hz=source_hz,
        )
        for slot in sorted({it[2] for it in items}):
            k = [i for i, it in enumerate(items) if it[2] == slot]
            xs = x[k]
            vs = time_mask[None, :] & np.isfinite(xs)
            _, _, statistic, row_valid = _slot_stats(entry, slot, xs, vs, pseudo_time)
            unit = "count" if converted else (group.unit or entry.accepts_groups[group.name])
            group_scale, floor, static_rms = _group_norm(
                statistic, row_valid, xs, vs, unit=unit, pseudo_time=pseudo_time
            )
            out[(id(group), slot)] = (group_scale, floor, len(k), static_rms, converted)
    return out


def window_length(
    entry: Entry, *, n_rows: int, rate_hz: float, max_tokens: int | None = None
) -> int:
    """Maximum number of time samples in a window.

    An optional token limit shortens the window to fit the number of rows.
    fNIRS uses up to 30 seconds, rounded up to a complete patch.
    """
    if n_rows < 1 or not np.isfinite(rate_hz) or rate_hz <= 0:
        raise PreprocessError("Expected a positive row count and sample rate")
    window_rows = min(n_rows, entry.canvas[0])
    row_cells = math.ceil(window_rows / entry.patch[0])
    budget = entry.max_tokens if max_tokens is None else int(max_tokens)
    if budget < row_cells:
        raise PreprocessError(f"A complete time step requires at least {row_cells} tokens")
    high = min(entry.canvas[-1], budget // row_cells * entry.patch[-1])
    if entry.key.endswith("fnirs"):
        return min(high, math.ceil(30.0 * rate_hz / entry.patch[-1]) * entry.patch[-1])
    return high


def rate_resolution(
    entry: Entry, groups: Sequence[GroupSignal], *, pseudo_time: bool = False
) -> dict:
    """Return native and supported sampling rates for a set of groups."""
    if not groups:
        raise PreprocessError("Provide at least one sensor group")
    source_rates = {
        g.name: source_rate_hz(fs_nominal=g.fs, bin_size_s=g.bin_size_s) for g in groups
    }
    if len(source_rates) != len(groups):
        raise PreprocessError("Combine channels of the same sensor group into a single GroupSignal")
    count_rates = [source_rates[g.name] for g in groups if g.kind() in NONCONTINUOUS]
    rate = resolve_rate(
        entry,
        source_hz=min(source_rates.values()),
        pseudo_time=pseudo_time,
        count_source_hz=min(count_rates) if count_rates else None,
        has_count_source=bool(count_rates),
    )
    rate["source_rates_hz"] = source_rates
    return rate


def _check_fnirs_rows(mapping):
    """Warn if any source-detector pairs lack a matching HbO or HbR channel."""
    groups_of = {}
    for item in mapping:
        groups_of.setdefault(item[3], set()).add(item[0].name)
    given = {item[0].name for item in mapping}
    single = sorted(pos for pos, g in groups_of.items() if len(g) == 1)
    if len(given) > 1 and single:
        warnings.warn(
            f"human/fnirs: {len(single)} of {len(groups_of)} rows hold only one of HbO / HbR (e.g. {single[:4]}). The "
            "tokenizer was trained with both chromophores of a source-detector pair on one row. Give the two groups the "
            "same pair names (chromophore markers such as ' hbo' / '_HbR' are stripped) or pass positions=.",
            stacklevel=3,
        )


def prepare_grid(
    entry: Entry,
    groups: GroupSignal | Sequence[GroupSignal],
    *,
    rate_hz: float | None = None,
    window_start_s: float = 0.0,
    n_time: int | None = None,
    static_response: int | None = None,
    max_tokens: int | None = None,
) -> list[Prepared]:
    """Prepare one time interval, splitting large channel sets into row blocks.

    Positions shared across sensor groups occupy distinct components of a
    single row. Each block uses the same time base and group scale floors.
    Use n_time to select a shorter interval, or static_response to read one
    stimulus column and normalize it by the group RMS.
    """
    pseudo_time = static_response is not None
    if isinstance(groups, GroupSignal):
        groups = [groups]
    if entry.layout != "grid_2d" or entry.key == "behavior/continuous":
        raise PreprocessError(f"{entry.key}: use prepare_behavior / prepare_volume")
    if not np.isfinite(window_start_s):
        raise PreprocessError("window_start_s must be finite")
    if static_response is not None and (window_start_s != 0 or n_time is not None):
        raise PreprocessError("Use only static_response to select a stimulus column")
    mapping, positions = _mapping(entry, groups)
    if entry.key == "human/fnirs":
        _check_fnirs_rows(mapping)
    rate = rate_resolution(entry, groups, pseudo_time=pseudo_time)
    hz = float(rate["effective_native_hz"]) if rate_hz is None else float(rate_hz)
    if not any(abs(hz - c) <= 1e-9 * max(1.0, c) for c in rate["candidates_hz"]):
        raise PreprocessError(
            f"{entry.key}: rate {hz} Hz is outside the supported rates {rate['candidates_hz']} "
            f"(native rate clamped to {list(entry.supported_rate_hz)})"
        )
    source_hz = min(rate["source_rates_hz"].values())
    if not pseudo_time:
        continuous = [
            np.asarray(g.data).shape[1]
            for g in groups
            if g.kind() not in NONCONTINUOUS and hz < g.fs * (1 - 1e-9)
        ]
        if continuous and min(continuous) < antialias_min_samples():
            raise PreprocessError(
                f"{entry.key}: record shorter than {antialias_min_samples()} samples "
                "cannot be anti-aliased. Read it at its native rate"
            )
    rate["selected_rate_hz"] = hz
    high = window_length(entry, n_rows=len(positions), rate_hz=hz, max_tokens=max_tokens)
    if pseudo_time:
        frames = min(np.asarray(g.data).shape[1] for g in groups)
        if not isinstance(static_response, (int, np.integer)) or not 0 <= static_response < frames:
            raise PreprocessError(f"static response {static_response} outside 0..{frames - 1}")
        n, start = 1, int(static_response) / hz
    else:
        n = high if n_time is None else int(n_time)
        start = float(window_start_s)
    if not 0 < n <= high:
        raise PreprocessError(
            f"{entry.key}: n_time {n} outside 1..{high} at {hz} Hz for {len(positions)} rows"
        )
    population = _population(
        entry, mapping, hz=hz, start=start, n=n, pseudo_time=pseudo_time, source_hz=source_hz
    )
    blocks = []
    for offset in range(0, len(positions), entry.canvas[0]):
        blocks.append(
            _grid_block(
                entry,
                mapping,
                positions,
                offset,
                population,
                hz=hz,
                start=start,
                n=n,
                rate=rate,
                pseudo_time=pseudo_time,
                source_hz=source_hz,
            )
        )
    return blocks


def _grid_block(
    entry,
    mapping,
    positions,
    offset,
    population,
    *,
    hz,
    start,
    n,
    rate,
    pseudo_time=False,
    source_hz=None,
):
    block_positions = positions[offset : offset + entry.canvas[0]]
    dest = {p: i for i, p in enumerate(block_positions)}
    target = np.zeros((entry.in_channels, *entry.canvas), np.float32)
    mask = np.zeros_like(target, dtype=bool)
    physical_scale = np.ones((entry.in_channels, entry.canvas[0], 1), np.float64)
    physical_offset = np.zeros_like(physical_scale)
    physical_units = [["absent"] * entry.canvas[0] for _ in range(entry.in_channels)]
    window = dict(
        window_mean=np.zeros((entry.in_channels, entry.canvas[0], 1), np.float32),
        window_row_std=np.zeros((entry.in_channels, entry.canvas[0], 1), np.float32),
        window_scale=np.ones((entry.in_channels, entry.canvas[0], 1), np.float32),
        window_row_valid=np.zeros((entry.in_channels, entry.canvas[0]), bool),
        window_group_scale=np.ones((entry.in_channels, 1, 1), np.float32),
        window_group_floor=np.zeros((entry.in_channels, 1, 1), np.float32),
    )
    grouped: dict[int, list] = {}
    for item in mapping:
        if item[3] in dest:
            grouped.setdefault(id(item[0]), []).append(item)
    for items in grouped.values():
        group = items[0][0]
        mode = _grid_mode(entry, items[0][2], pseudo_time)
        values = _group_values(group, [it[1] for it in items])
        x, time_mask, converted = _window_values(
            group,
            values,
            mode,
            hz=hz,
            start=start,
            n=n,
            pseudo_time=pseudo_time,
            source_hz=source_hz,
        )
        report = hz if converted else 1.0
        unit = group.unit or entry.accepts_groups[group.name]
        for slot in sorted({it[2] for it in items}):
            k = [i for i, it in enumerate(items) if it[2] == slot]
            xs = x[k]
            vs = time_mask[None, :] & np.isfinite(xs)
            center, mean, statistic, row_valid = _slot_stats(entry, slot, xs, vs, pseudo_time)
            group_scale, floor, _, static_rms, _ = population[(id(group), slot)]
            if static_rms is not None:
                statistic = np.where(row_valid, static_rms, 0.0)
            scale = np.maximum(statistic, floor)
            xn = (xs - mean[:, None]) / scale[:, None] if center else xs / scale[:, None]
            for j, i in enumerate(k):
                d = dest[items[i][3]]
                v = vs[j] & np.isfinite(xn[j])
                target[slot, d, :n] = np.where(v, xn[j], 0)
                mask[slot, d, :n] = v
                physical_scale[slot, d, 0] = scale[j] * report
                physical_offset[slot, d, 0] = mean[j] * report if center else 0.0
                physical_units[slot][d] = unit
                window["window_mean"][slot, d, 0] = mean[j] * report
                window["window_row_std"][slot, d, 0] = statistic[j] * report
                window["window_scale"][slot, d, 0] = scale[j] * report
                window["window_row_valid"][slot, d] = row_valid[j]
    best = {}
    for (_gid, slot), (group_scale, floor, n_rows, _, converted) in population.items():
        if slot not in best or n_rows > best[slot][0]:
            factor = hz if converted else 1.0
            best[slot] = (n_rows, group_scale * factor, floor * factor)
    for slot, (_, group_scale, floor) in best.items():
        window["window_group_scale"][slot, 0, 0] = group_scale
        window["window_group_floor"][slot, 0, 0] = floor
    if not mask.any():
        raise PreprocessError(
            f"{entry.key}: empty observation in rows {offset}..{offset + len(block_positions)}"
        )
    return Prepared(
        entry=entry.key,
        input=target,
        mask=mask,
        rate_hz=hz,
        n_time=n,
        window_start_s=start,
        rows=list(block_positions),
        row_offset=offset,
        total_rows=len(positions),
        physical_scale=physical_scale,
        physical_offset=physical_offset,
        physical_units=physical_units,
        window=window,
        rate_resolution=dict(rate),
        extra=dict(static_response=int(round(start * hz))) if pseudo_time else {},
    )


# Behavior


def prepare_behavior(
    entry: Entry,
    variable: str,
    data: np.ndarray,
    *,
    fs: float | None = None,
    timestamps: np.ndarray | None = None,
    unit: str = "au",
    start_sample: int = 0,
    n_time: int | None = None,
    allow_excluded: bool = False,
) -> Prepared:
    """Prepare a continuous variable at its native sampling rate.

    Provide a 1D series and either a positive frequency or increasing timestamps
    in seconds. Timestamps define the nominal rate through the median interval.
    Each variable has its own normalization rule. Fixed ranges use the declared
    physical unit, for example percentages for oxygen saturation.
    """
    if entry.key != "behavior/continuous":
        raise PreprocessError("prepare_behavior is for behavior/continuous")
    if variable in EXCLUDED_BEHAVIOR_VARIABLES and not allow_excluded:
        raise PreprocessError(
            f"{variable!r} encodes tracking confidence and is excluded by default"
        )
    policy = variable_policy(variable)
    if not policy["include"]:
        raise PreprocessError(f"Unsupported behavior variable {variable!r}")
    if fs is not None and timestamps is not None:
        raise PreprocessError("Give either fs or timestamps for behavior")
    if variable == "psg_spo2" and unit != "%":
        raise PreprocessError("For psg_spo2, use percentages and unit='%'")
    x = np.asarray(data)
    if x.ndim != 1:
        raise PreprocessError(f"Behavior data must be one variable (1-D), got {x.shape}")
    if timestamps is not None:
        if x.size < 2:
            raise PreprocessError("Provide at least two timestamps to estimate the sample rate")
        ts = np.asarray(timestamps, np.float64)
        if ts.shape != x.shape or not (np.isfinite(ts).all() and (np.diff(ts) > 0).all()):
            raise PreprocessError(
                "Behavior timestamps must be finite, strictly increasing, one per sample"
            )
        hz = 1 / np.median(np.diff(ts))
    elif fs is not None:
        hz = float(fs)
    else:
        raise PreprocessError("Provide fs or timestamps in seconds")
    if not np.isfinite(hz) or hz <= 0:
        raise PreprocessError("Expected a finite, positive sampling frequency")
    n = entry.canvas[-1] if n_time is None else int(n_time)
    if not 0 < n <= entry.canvas[-1]:
        raise PreprocessError(f"Behavior n_time {n} outside 1..{entry.canvas[-1]}")
    start = int(start_sample)
    if not 0 <= start < len(x):
        raise PreprocessError("start_sample outside the record")
    y = x[start : start + n].astype(np.float32)
    valid = np.isfinite(y)
    normalize = policy["normalize"]
    if normalize not in wn.BEHAVIOR_NORMALIZES:
        raise PreprocessError(f"Unknown normalization for {variable!r}: {normalize!r}")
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
        statistic, group, floor = np.array([scale]), scale, 0.0
    else:
        center = normalize == "center_scale"
        mean, statistic, _, row_valid = wn.window_row_stats(y[None], valid[None], center=center)
        group, floor = wn.window_group_norm(statistic, row_valid, unit=unit, behavior=True)
        floor = max(floor, wn.behavior_abs_floor(unit))
        scale = max(float(statistic[0]), floor)
        offset = float(mean[0]) if center else 0.0
    mean = float(mean[0])
    y = (np.asarray(y, np.float64) - offset) / scale
    target = np.zeros((1, *entry.canvas), np.float32)
    mask = np.zeros_like(target, dtype=bool)
    valid &= np.isfinite(y)
    target[0, 0, : len(y)] = np.where(valid, y, 0)
    mask[0, 0, : len(y)] = valid
    if not mask.any():
        raise PreprocessError(f"Behavior {variable}: no finite observation in the window")
    window = dict(
        window_mean=np.full((1, entry.canvas[0], 1), mean, np.float32),
        window_row_std=np.full((1, entry.canvas[0], 1), statistic[0], np.float32),
        window_scale=np.full((1, entry.canvas[0], 1), scale, np.float32),
        window_row_valid=np.full((1, entry.canvas[0]), bool(row_valid[0])),
        window_group_scale=np.full((1, 1, 1), group, np.float32),
        window_group_floor=np.full((1, 1, 1), floor, np.float32),
    )
    return Prepared(
        entry=entry.key,
        input=target,
        mask=mask,
        rate_hz=float(hz),
        n_time=n,
        window_start_s=float(ts[start]) if timestamps is not None else start / float(hz),
        rows=[variable],
        total_rows=1,
        physical_scale=np.array([[[scale]]], np.float64),
        physical_offset=np.array([[[offset]]], np.float64),
        physical_units=[[unit]],
        window=window,
        rate_resolution={**resolve_rate(entry, source_hz=hz), "selected_rate_hz": float(hz)},
        extra=dict(variable=variable, normalize=normalize, start_sample=start),
    )


# Registered fMRI volumes


@dataclass
class VolumeStatistics:
    """Voxel and global statistics for an entire run."""

    mean_volume: np.ndarray
    std_volume: np.ndarray
    brain_mask: np.ndarray
    std_floor: float
    global_mean: float
    global_std: float

    def validate(self) -> None:
        """Check the spatial grid and the statistics required inside the mask."""
        mask = np.asarray(self.brain_mask)
        if mask.ndim != 3 or mask.dtype != np.bool_ or not mask.any():
            raise PreprocessError("Provide a nonempty three-dimensional Boolean brain mask")
        for image in (self.mean_volume, self.std_volume):
            if image.shape != mask.shape or not np.isfinite(image[mask]).all():
                raise PreprocessError(
                    "The mean and standard deviation must be finite inside the brain mask and match its shape"
                )
        if np.any(self.std_volume[mask] < 0):
            raise PreprocessError("Voxel standard deviations must be nonnegative")
        if not np.isfinite([self.std_floor, self.global_std, self.global_mean]).all():
            raise PreprocessError("Run statistics must be finite")
        if self.std_floor <= 0 or self.global_std < 0:
            raise PreprocessError(
                "Expected a positive scale floor and a nonnegative global standard deviation"
            )


def volume_statistics(
    run: np.ndarray, template_mask: np.ndarray, *, absmax: np.ndarray | None = None
) -> VolumeStatistics:
    """Compute run-level statistics from registered volumes of shape [T, X, Y, Z].

    Use the MNI 2 mm template grid for humans and MEBRAIN 1 mm for monkeys.
    The brain mask excludes nonfinite voxels and voxels with a peak amplitude
    below 0.1% of the maximum within the supplied template mask.
    """
    x = np.asarray(run, np.float64)
    if x.ndim != 4 or not x.shape[0]:
        raise PreprocessError(f"fMRI run must be [T, X, Y, Z], got {x.shape}")
    tmask = np.asarray(template_mask, bool)
    if tmask.shape != x.shape[1:]:
        raise PreprocessError(
            f"template mask {tmask.shape} does not match the run grid {x.shape[1:]}"
        )
    mean = x.mean(0)
    std = x.std(0)
    peak = np.abs(x).max(0) if absmax is None else np.abs(np.asarray(absmax, np.float64))
    if peak.shape != tmask.shape:
        raise PreprocessError(f"Expected peak amplitudes on grid {tmask.shape}")
    finite = tmask & np.isfinite(peak)
    threshold = 1e-3 * float(peak[finite].max()) if finite.any() else np.inf
    mask = finite & (peak > threshold) & np.isfinite(mean) & np.isfinite(std)
    if not mask.any():
        raise PreprocessError("empty fMRI brain mask")
    mean = np.where(mask, mean, 0.0)
    std = np.where(mask, np.maximum(std, 0.0), 0.0)
    m, s = mean[mask], std[mask]
    gmean = float(m.mean())
    gstd = float(np.sqrt(np.mean(s * s + (m - gmean) ** 2)))
    return VolumeStatistics(
        mean_volume=mean,
        std_volume=std,
        brain_mask=mask,
        std_floor=compute_std_floor(s, unit="au"),
        global_mean=gmean,
        global_std=gstd,
    )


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
            source_slices.append(slice(begin, begin + capacity))
            dest_slices.append(slice(0, capacity))
        else:
            pad = (capacity - size) // 2
            source_slices.append(slice(None))
            dest_slices.append(slice(pad, pad + size))
    return tuple(source_slices), tuple(dest_slices)


def prepare_volume(
    entry: Entry,
    stats: VolumeStatistics,
    *,
    frames: np.ndarray | None = None,
    tr_s: float,
    voxel_size_mm=None,
) -> Prepared:
    """Place one or two standardized fMRI frames or two run-level maps on the model grid."""
    if entry.layout != "volume_4d":
        raise PreprocessError(f"{entry.key} is not an fMRI entry")
    if not np.isfinite(tr_s) or tr_s <= 0:
        raise PreprocessError("tr_s must be a finite, positive repetition time in seconds")
    stats.validate()
    mask = stats.brain_mask
    if voxel_size_mm is not None:
        spacing = np.atleast_1d(np.asarray(voxel_size_mm, dtype=float))
        expected = 2 if entry.species == "human" else 1
        if spacing.shape not in {(1,), (3,)} or not np.allclose(spacing, expected):
            raise PreprocessError(f"{entry.key} expects {expected} mm isotropic voxels")
    if entry.representation == "dynamic":
        if frames is None:
            raise PreprocessError("dynamic fMRI needs frames")
        x = np.asarray(frames)
        if x.ndim != 4 or not 0 < x.shape[0] <= entry.canvas[0]:
            raise PreprocessError(
                f"dynamic fMRI frames must be [<= {entry.canvas[0]}, X, Y, Z], got {x.shape}"
            )
        if x.shape[1:] != mask.shape or not np.isfinite(x[:, mask]).all():
            raise PreprocessError("Expected finite values within the registered brain mask")
        # Promote the denominator to float64 before dividing.
        x = (x - stats.mean_volume) / np.maximum(
            stats.std_volume, np.asarray(stats.std_floor, np.float64)
        )
        x = x[None]
    else:
        if frames is not None:
            raise PreprocessError("Static fMRI uses run statistics only")
        mean, std = stats.mean_volume, stats.std_volume
        floor = compute_std_floor(std[mask], unit="au")
        median = max(float(np.median(std[mask])), floor)
        x = np.stack(
            [
                (mean - float(stats.global_mean)) / max(float(stats.global_std), 1e-6),
                np.clip(np.log(np.maximum(std, floor) / median), -3, 3),
            ]
        )[:, None]
    x = np.asarray(x, np.float32)
    target = np.zeros((entry.in_channels, *entry.canvas), np.float32)
    valid = np.zeros_like(target, dtype=bool)
    src, dst = _placement(mask, entry.canvas[1:])
    foreground = mask[src]
    x = x[(slice(None), slice(None), *src)]
    if not np.isfinite(x[:, :, foreground]).all():
        raise PreprocessError("Nonfinite standardized values inside the brain mask")
    if entry.representation == "static":
        for c in range(x.shape[0]):
            x[c, :, ~foreground] = float(x[c, :, foreground].min())
    else:
        # A nonfinite background can occur in an otherwise valid masked image.
        # Clear it before multiplying because NaN multiplied by zero is still NaN.
        x[~np.isfinite(x)] = 0
        x *= foreground[None, None]
    target[(slice(None), slice(0, x.shape[1]), *dst)] = x
    valid[(slice(None), slice(0, x.shape[1]), *dst)] = foreground[None, None]
    return Prepared(
        entry=entry.key,
        input=target,
        mask=valid,
        rate_hz=1.0 / tr_s,
        n_time=x.shape[1],
        window_start_s=0.0,
        rows=[],
        total_rows=0,
        rate_resolution={
            **resolve_rate(entry, source_hz=1.0 / tr_s),
            "selected_rate_hz": 1.0 / tr_s,
            "native_tr_s": tr_s,
        },
        extra=dict(
            volume_placement=dict(
                source=[(v.start, v.stop) for v in src],
                destination=[(v.start, v.stop) for v in dst],
            ),
            voxel_size_mm=voxel_size_mm,
        ),
    )
