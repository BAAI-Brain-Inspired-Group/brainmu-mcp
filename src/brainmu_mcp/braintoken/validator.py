from __future__ import annotations

import threading
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .._braintoken import preprocess as pp
from .._braintoken.registry import registry, variable
from ..array_io import open_npz
from ..representations.spatial import sensor_geometry
from .contracts import CANONICAL_NPZ_SCHEMAS, describe_entry
from .volume import VolumeRun, prepare_volume_run


def _scalar_str(arr: Any, default: str | None = None) -> str | None:
    if arr is None:
        return default
    val = np.asarray(arr)
    if val.ndim == 0:
        return str(val.item())
    if val.size == 1:
        return str(val.reshape(-1)[0])
    return str(val)


def _behavior_unit(z, variable_name: str) -> str:
    # The MCP input contract allows omitting the unit. SpO2 is always in percentage points.
    return _scalar_str(z.get("unit")) or ("%" if variable_name == "psg_spo2" else "au")


def _scalar_float(arr: Any, default: float | None = None) -> float | None:
    if arr is None:
        return default
    return float(np.asarray(arr).reshape(-1)[0])


def _str_list(arr: Any) -> list[str] | None:
    if arr is None:
        return None
    return [str(x) for x in np.asarray(arr).reshape(-1).tolist()]


# Training durations for the 1221 models are advisory, not tokenizer input limits.
_TRAINING_MINIMUM_S = {"eeg": 0.625, "ieeg": 0.625, "meg": 0.5, "fnirs": 30.0, "spike": 2.0, "calcium": 2.0}
_SAMPLE_LIMIT = 2**20
# Python 3.12–3.13 install warning filters and collectors process-wide.
_WARNING_LOCK = threading.Lock()


def _scale_sample(arr: np.ndarray, check_spo2: bool) -> tuple[np.ndarray, int, int, bool]:
    """Count all finite values and retain a bounded sample only for the p99 diagnostic."""
    flat = arr.ravel(order="K")
    stride = max(1, (flat.size + _SAMPLE_LIMIT - 1) // _SAMPLE_LIMIT)
    samples = []
    count = low_count = 0
    low_max, high_min = -np.inf, np.inf
    for start in range(0, flat.size, _SAMPLE_LIMIT):
        block = flat[start : start + _SAMPLE_LIMIT]
        finite = np.isfinite(block)
        if not finite.all():
            block = block[finite]
        samples.append(block[-count % stride :: stride].copy())
        count += len(block)
        if check_spo2:
            low = block <= 1.5
            n_low = int(low.sum())
            low_count += n_low
            if n_low:
                low_max = max(low_max, block[low].max())
            if n_low < len(block):
                high_min = min(high_min, block[~low].min())

    # For an even 50/50 split, the two central observations decide the
    # original median threshold, independently of the p99 subsample.
    low_spo2 = 2 * low_count > count
    if count and 2 * low_count == count:
        low_spo2 = bool(np.mean(np.asarray([low_max, high_min], dtype=arr.dtype)) <= 1.5)
    return np.concatenate(samples), count, stride, low_spo2


def _unit_scale_checks(
    entry_key: str,
    group_name: str,
    unit: str,
    arr: np.ndarray,
    errors: list[str],
    warnings_out: list[str],
) -> dict[str, float]:
    sample, count, stride, low_spo2 = _scale_sample(arr, group_name == "psg_spo2")
    if not count:
        errors.append(f"Group {group_name!r} contains 0 finite samples (all NaN/Inf).")
        return {}

    # Compute median per-channel temporal std on up to first 64 channels / 20000 samples
    sample_view = arr[..., : min(arr.shape[-1], 20000)]
    if sample_view.ndim == 3:
        sample_view = sample_view[0]
    if sample_view.ndim == 1:
        sample_view = sample_view[None, :]
    with _WARNING_LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        row_stds = np.nanstd(sample_view[:64].astype(np.float64), axis=-1)
    valid_stds = row_stds[np.isfinite(row_stds) & (row_stds > 0)]
    med_std = float(np.median(valid_stds)) if valid_stds.size else 0.0
    abs_p99 = float(np.percentile(np.abs(sample), 99, overwrite_input=True))

    if low_spo2:
        errors.append(
            "psg_spo2 values are <= 1.5 (fraction 0..1), but brainµ requires percentage points (e.g. 97.0, unit='%')."
        )
    elif unit == "V" and group_name in ("eeg", "ieeg", "emg", "ecg", "eog"):
        if med_std > 0.05:
            errors.append(
                f"Unit scale mismatch on {entry_key} ({group_name}): declared unit is 'V' (Volts), "
                f"but observed median channel std is {med_std:.4g} (99th |x| = {abs_p99:.4g}). "
                f"Raw values look like microvolts (uV) or millivolts (mV). Convert to Volts (e.g. * 1e-6 for uV) "
                f"WITHOUT z-scoring or filtering."
            )
        elif 0.0 < med_std < 1e-9:
            warnings_out.append(
                f"Unusually tiny Voltage std ({med_std:.3e} V) on {group_name}; verify values were not scaled by 1e-6 twice."
            )
        elif group_name == "eeg" and med_std >= 1e-3:
            warnings_out.append(
                f"Large median EEG std ({med_std:.4g} V). Check for artifacts and verify any mV to V conversion."
            )
    elif entry_key == "human/fnirs" and unit == "M":
        if med_std > 1e-2:
            errors.append(
                f"Unit scale mismatch on human/fnirs ({group_name}): declared unit is Molar ('M'), "
                f"but median channel std is {med_std:.4g}. Raw light intensity, OD, or uM/mM concentrations must be converted to Molar (M)."
            )
    elif entry_key == "human/meg":
        if group_name in ("mag", "grad_axial") and med_std > 1e-6:
            errors.append(
                f"Unit scale mismatch on human/meg ({group_name}): declared unit is Tesla ('T'), "
                f"but median std is {med_std:.4g} (likely fT or pT; convert to Tesla)."
            )
        if group_name == "grad_planar" and med_std > 1e-4:
            errors.append(
                f"Unit scale mismatch on human/meg (grad_planar): declared unit is 'T/m', "
                f"but median std is {med_std:.4g} (convert to T/m)."
            )

    return {
        "finite_fraction": round(count / arr.size, 5),
        "abs_p99_finite_sample_stride": stride,
        "abs_p99_sample_count": len(sample),
        "median_channel_std": med_std,
        "abs_p99": abs_p99,
    }


def _groups(z, entry) -> list[pp.GroupSignal]:
    """Parse the same named signal arrays for validation, encoding and reference QC."""
    multi = entry.key in CANONICAL_NPZ_SCHEMAS["multi_group_grid"]["applies_to"]
    named = "groups" in z
    if multi and not named:
        raise ValueError(f"{entry.key} requires 'groups' and data_<group> arrays.")
    if named:
        if "data" in z or "group" in z:
            raise ValueError("Ambiguous grid input. Choose data with group, or groups with data_<group>.")
        names = _str_list(z["groups"])
        if not names or len(set(names)) != len(names) or (not multi and len(names) != 1):
            raise ValueError(f"Supply distinct groups for {entry.key} and only one for a single-group entry.")
    else:
        names = [_scalar_str(z.get("group"), next(iter(entry.accepts_groups)))]
    groups = []
    for name in names:
        if name not in entry.accepts_groups:
            raise ValueError(f"Group {name!r} not accepted by {entry.key}. Choose from {sorted(entry.accepts_groups)}.")
        suffix = f"_{name}" if named else ""
        key = "data" + suffix
        if key not in z:
            raise ValueError(f"Missing required key {key!r} for {entry.key}.")
        data = np.asarray(z[key])
        if data.ndim not in (2, 3) or not data.size or data.dtype.kind not in "iuf":
            raise ValueError(f"{key} must be numeric [C, T] or [W, C, T], got {data.shape} {data.dtype}.")
        if groups and data.shape[:-2] != groups[0].data.shape[:-2]:
            raise ValueError("All groups must share the same window count and layout.")
        fs = _scalar_float(z.get("fs" + suffix, z.get("fs")))
        if fs is None or not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"Supply a finite positive fs for {name}.")
        expected = entry.accepts_groups[name]
        unit = _scalar_str(z.get("unit" + suffix, z.get("unit")), expected)
        if unit != expected:
            raise ValueError(f"Expected {name} in {expected!r}, received {unit!r}. Convert the signal before encoding.")
        default_bin = 1 / fs if name in ("spike_count", "spike_rate") else None
        slots = z.get("slots" + suffix)
        group = pp.GroupSignal(
            name=name, data=data, fs=fs, unit=unit,
            channel_names=_str_list(z.get("channel_names" + suffix)),
            positions=_str_list(z.get("positions" + suffix)),
            slots=None if slots is None else np.asarray(slots, dtype=int).tolist(),
            bin_size_s=_scalar_float(z.get("bin_size" + suffix if named else "bin_size_s"), default_bin),
        )
        for field in ("channel_names", "positions", "slots"):
            values = getattr(group, field)
            if values is not None and len(values) != data.shape[-2]:
                raise ValueError(f"{field}{suffix} must have one value per channel in {key}.")
        groups.append(group)

    durations = {g.name: g.data.shape[-1] / g.fs for g in groups}
    if max(durations.values()) - min(durations.values()) > 1e-6:
        raise ValueError("Signal groups must cover the same duration in seconds. Check sampling rates and align "
                         f"the source intervals before encoding. Got {durations}.")
    return groups


def _check_grid_metadata(z, entry, groups, sliced):
    mapping, positions = pp._mapping(entry, groups)
    sensor_geometry(z, mapping, positions)
    if entry.key == "human/fnirs" and len({g.name for g in groups}) > 1:
        hbo = {pos for group, _, _, pos in mapping if group.name == "hbo"}
        hbr = {pos for group, _, _, pos in mapping if group.name == "hbr"}
        if hbo != hbr:
            raise ValueError(f"fNIRS optode pair mismatch. Match HbO and HbR positions for {sorted(hbo ^ hbr)[:4]}.")
    if "timestamps_s" in z:
        ts = np.asarray(z["timestamps_s"], np.float64)
        if (sliced or not ts.size or any(g.fs != groups[0].fs or ts.shape != (g.data.shape[-1],) for g in groups)
                or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any()):
            raise ValueError("timestamps_s requires one strictly increasing shared continuous sample clock [T].")
        if "t_start_s" in z and abs(float(np.asarray(z["t_start_s"]).item()) - ts[0]) > 1e-6:
            raise ValueError("t_start_s conflicts with timestamps_s[0].")
        end = np.asarray(z.get("t_end_s"))
        if end.size == 1 and end.dtype.kind in "fiu" and (end.item() - ts[-1]) * groups[0].fs > 1.5:
            raise ValueError("Gap before t_end_s exceeds 1.5 sample periods. Check the end of the final sample.")
        if np.any(np.diff(ts) * groups[0].fs > 1.5):
            raise ValueError("Gap in timestamps_s longer than 1.5 sample periods. Split the recording or pad missing samples with NaN.")
    return positions


def _check_sliced_observations(arrays, errors):
    """A valid first window does not guarantee observations in every subsequent window."""
    for i in range(len(arrays[0])):
        if not any(np.isfinite(a[i]).any() for a in arrays):
            errors.append(f"Pre-sliced window {i} has no finite samples across any signal group.")
            return


def validate_prepared_npz(
    npz_path: str | Path,
    entry_key: str,
    max_freq_interest_hz: float | None = None,
    *,
    rate_hz: float | None = None,
    _source: Mapping[str, np.ndarray] | None = None,
    _volumes: list[VolumeRun] | None = None,
) -> dict[str, Any]:
    """Validate a prepared canonical .npz file against brainµ's exact entry contract (CPU-only, fast)."""
    reg = registry()
    if entry_key not in reg:
        return {
            "status": "error",
            "errors": [f"Unknown entry {entry_key!r}. Valid entries: {sorted(reg.keys())}"],
        }

    p = Path(npz_path).expanduser().resolve()
    if not p.is_file():
        return {"status": "error", "errors": [f"File not found: {p}"]}

    entry_obj = reg[entry_key]
    contract = describe_entry(entry_key)
    schema_family = contract["canonical_npz_schema"]
    if rate_hz is not None and (not np.isfinite(rate_hz) or rate_hz <= 0 or schema_family in ("behavior_1d", "fmri_volume_4d")):
        return {"status": "error", "errors": ["rate_hz must be finite and positive and applies only to grid data."]}
    errors: list[str] = []
    warnings_out: list[str] = []
    stats_summary: dict[str, Any] = {}
    minimum = _TRAINING_MINIMUM_S.get(entry_obj.modality)
    if minimum is not None:
        stats_summary["training_minimum_window_s"] = minimum
    window_count = None
    duration_s = None

    source = open_npz(p) if _source is None else nullcontext(_source)
    with source as z:
        keys = sorted(z.keys())
        if entry_key.endswith(("/eeg", "/ieeg")) and "bandpass_hz" in z and "sample_clean_mask" in z:
            errors.append("This file contains prefiltered analysis data. Encode brainmu_clean_input.npz "
                          "or the unfiltered recording instead.")

        if schema_family == "behavior_1d":
            for req in ("data", "variable"):
                if req not in z:
                    errors.append(f"Missing required key {req!r} for behavior/continuous (present: {keys}).")
            if "fs" not in z and "timestamps_s" not in z:
                errors.append("behavior/continuous requires either 'fs' or 'timestamps_s'.")
            if not errors:
                var_name = _scalar_str(z["variable"]) or ""
                allow_excl = bool(np.asarray(z["allow_excluded"]).item()) if "allow_excluded" in z else False
                if var_name in pp.EXCLUDED_BEHAVIOR_VARIABLES and not allow_excl:
                    errors.append(
                        f"Variable {var_name!r} is an excluded pose confidence score, not a physical quantity."
                    )
                else:
                    try:
                        vpol = variable(var_name)
                        if not vpol.get("include"):
                            errors.append(f"Behavior variable {var_name!r} is marked include=False in the training vocabulary.")
                    except KeyError:
                        errors.append(
                            f"Undeclared behavior variable {var_name!r}. Call get_model_contracts(entry='behavior/continuous', include_behavior_vocab=True) to pick a matching declared variable."
                        )
                arr = np.asarray(z["data"])
                if arr.ndim not in (1, 2):
                    errors.append(f"behavior/continuous 'data' must be 1-D [T] or 2-D [W, T], got shape {arr.shape}.")
                elif not arr.size:
                    errors.append("Empty behavior data.")
                elif arr.ndim == 2:
                    window_count = len(arr)
                    if "timestamps_s" in z or "fs" not in z:
                        errors.append("Pre-sliced behavior requires fs and optional window_times_s instead of timestamps_s.")
                    elif (_scalar_float(z["fs"]) or 0) > 0:
                        duration_s = arr.shape[1] / _scalar_float(z["fs"])
                    if arr.shape[1] > entry_obj.canvas[-1]:
                        errors.append(f"Pre-sliced behavior windows exceed {entry_obj.canvas[-1]} samples. Split each window.")
                unit = _behavior_unit(z, var_name)
                if not errors:
                    stats_summary["behavior"] = _unit_scale_checks(entry_key, var_name, unit, arr, errors, warnings_out)
                    first_1d = arr if arr.ndim == 1 else arr[0]
                    fs = _scalar_float(z["fs"]) if "fs" in z else None
                    ts = np.asarray(z["timestamps_s"], np.float64) if "timestamps_s" in z else None
                    try:
                        if ts is None and (fs is None or not np.isfinite(fs) or fs <= 0):
                            raise ValueError("Provide a finite positive behavior fs.")
                        if ts is not None and ts.size < 2:
                            raise ValueError("At least two timestamps_s are required to infer a behavior rate.")
                        n_try = min(len(first_1d), entry_obj.canvas[-1])
                        prepared = pp.prepare_behavior(
                            entry_obj,
                            var_name,
                            first_1d,
                            fs=fs if ts is None else None,
                            timestamps=ts,
                            unit=unit,
                            n_time=n_try,
                            allow_excluded=allow_excl,
                        )
                        if ts is not None and np.any(np.diff(ts) * prepared.rate_hz > 1.5):
                            warnings_out.append("Gap longer than 1.5 sample periods in behavior timestamps_s. "
                                                "Encoding uses adjacent samples at the median rate. Check timing or split the recording.")
                    except Exception as exc:
                        errors.append(f"prepare_behavior dry-run failed: {exc}")

        elif schema_family == "fmri_volume_4d":
            try:
                volume = prepare_volume_run(z, entry_obj)
                stats_summary["fmri"] = {
                    **volume.geometry,
                    "run_shape": volume.run_shape,
                    "provided_frames": len(volume.run),
                    "brain_mask_voxels": int(volume.stats.brain_mask.sum()),
                    "tr_s": volume.tr_s,
                    "t_start_s": volume.t_start_s,
                    "time_origin_source": volume.time_origin_source,
                    "n_windows": 1 if volume.pairs is None else len(volume.pairs),
                }
                if volume.time_origin_source == "default_zero":
                    warnings_out.append("Frame 0 defaults to 0 s. Check StartTime in the matching BOLD JSON. "
                                        "For slice-time-corrected data copy it to t_start_s in both inputs.")
                if "affine" in volume.geometry and "space" not in volume.geometry:
                    warnings_out.append("Affine supplied without space. Specify the registered template name for ROI queries.")
                if volume.frame_indices is None and len(volume.run) <= 2:
                    warnings_out.append("Only one or two frames supplied as a complete run. For excerpts use frames, "
                                        "frame_indices and original whole-run statistics.")
                if volume.pairs is not None:
                    starts, stops = volume.source_pairs().T
                    width = entry_obj.canvas[0]
                    changed = (starts % width != 0) | (stops - starts != np.minimum(width, volume.n_frames - starts))
                    if changed.any():
                        warnings_out.append(f"{changed.sum()} dynamic windows differ from the default pairing from "
                                            "frame 0. Pairing can change IDs and frame-to-frame variation. "
                                            "For matched comparisons select tokens from the full run.")
                if _volumes is not None:
                    _volumes.append(volume)
            except ValueError as exc:
                errors.append(f"prepare_volume dry-run failed: {exc}")

        else:  # continuous or pre-sliced sensor grids
            try:
                groups = _groups(z, entry_obj)
                sliced = groups[0].data.ndim == 3
                if sliced:
                    window_count = len(groups[0].data)
                duration_s = min(g.data.shape[-1] / g.fs for g in groups)
                for g in groups:
                    channels, samples = g.data.shape[-2:]
                    if entry_key.endswith(("/eeg", "/ieeg")) and channels > 1024 and samples <= 256:
                        errors.append(f"Data shape {g.data.shape} looks transposed. Use [channels, samples].")
                    stats_summary[g.name] = {
                        "shape": list(g.data.shape), "fs_hz": g.fs, "unit": g.unit,
                        **_unit_scale_checks(entry_key, g.name, g.unit, g.data, errors, warnings_out),
                    }
                if not errors:
                    first = [replace(g, data=g.data[0]) for g in groups] if sliced else groups
                    with _WARNING_LOCK, warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        positions = _check_grid_metadata(z, entry_obj, first, sliced)
                        rate_info = pp.rate_resolution(entry_obj, first)
                        sel_hz = float(rate_info["effective_native_hz"] if rate_hz is None else rate_hz)
                        max_n = pp.window_length(entry_obj, n_rows=len(positions), rate_hz=sel_hz)
                        n = max(1, round(duration_s * sel_hz))
                        if sliced and n > max_n:
                            raise ValueError(f"Pre-sliced window ({duration_s:g} s) exceeds {max_n / sel_hz:g} s "
                                             f"at {sel_hz:g} Hz. Split each window before encoding.")
                        blocks = pp.prepare_grid(entry_obj, first, n_time=min(max_n, n), rate_hz=sel_hz)
                    warnings_out.extend(dict.fromkeys(str(wmsg.message) for wmsg in caught))
                    stats_summary["dry_run"] = {
                        "effective_rate_hz": sel_hz,
                        "rate_candidates_hz": list(rate_info["candidates_hz"]),
                        "full_window_samples_at_effective_rate": max_n,
                        "full_window_seconds": round(max_n / sel_hz, 4),
                        "canvas_blocks_per_window": len(blocks),
                        "total_rows": blocks[0].total_rows,
                    }
                    if max_freq_interest_hz and max_freq_interest_hz > 30:
                        threshold = 800 if entry_key == "human/meg" else 256
                        if entry_key in ("human/meg", "human/eeg", "human/ieeg", "monkey/ieeg") and sel_hz < threshold:
                            warnings_out.append(
                                f"max_freq_interest_hz={max_freq_interest_hz} > 30 Hz, but effective rate is "
                                f"{sel_hz} Hz (< {threshold} Hz). Check the available bandwidth before encoding."
                            )
            except (ValueError, TypeError, IndexError, OverflowError) as exc:
                errors.append(f"prepare_grid dry-run failed (rate_hz={rate_hz}): {exc}")

        if "t_start_s" in z:
            start = np.asarray(z["t_start_s"])
            if start.size != 1 or start.dtype.kind not in "fiu" or not np.isfinite(start.item()):
                errors.append("t_start_s must be one finite scalar in seconds.")
        if "t_end_s" in z:
            end = np.asarray(z["t_end_s"])
            ts = z.get("timestamps_s")
            if (schema_family == "fmri_volume_4d" or ts is None or ts.ndim != 1 or ts.dtype.kind not in "iuf" or not ts.size
                    or end.size != 1 or end.dtype.kind not in "fiu" or not np.isfinite(end.item())
                    or end.item() <= float(ts[-1])):
                errors.append("t_end_s requires timestamps_s and a finite exclusive end after the last sample.")
        if "trial_id" in z:
            ids = z["trial_id"]
            if (window_count is None or ids.shape != (window_count,) or ids.dtype.kind not in "iuU"
                    or np.any(ids.astype(str) == "")):
                errors.append("trial_id requires one string or integer per pre-sliced window.")
        if window_count is None and "window_times_s" in z:
            errors.append("window_times_s is only supported for pre-sliced data.")
        if window_count is not None and "window_times_s" in z:
            times = np.asarray(z["window_times_s"], dtype=np.float64)
            if times.shape != (window_count, 2) or not np.isfinite(times).all() or np.any(times[:, 1] <= times[:, 0]):
                errors.append(f"window_times_s must have shape [{window_count}, 2] with finite end > start.")
            elif duration_s and not np.allclose(times[:, 1] - times[:, 0], duration_s, rtol=1e-5, atol=1e-6):
                errors.append(f"window_times_s must match each pre-sliced sample duration ({duration_s:g} s).")
        if window_count is not None and not errors:
            if "window_times_s" not in z and "trial_id" not in z:
                warnings_out.append("Pre-sliced windows have no trial_id or window_times_s. Times indicate trial "
                                    "order only. Supply IDs for pairing or recorded times for external alignment.")
            arrays = [z["data"]] if schema_family == "behavior_1d" else [g.data for g in groups]
            _check_sliced_observations(arrays, errors)

    status = "error" if errors else ("warning" if warnings_out else "pass")
    return {
        "status": status,
        "entry": entry_key,
        "schema_family": schema_family,
        "npz_path": str(p),
        "errors": errors,
        "warnings": warnings_out,
        "summary": stats_summary,
    }
