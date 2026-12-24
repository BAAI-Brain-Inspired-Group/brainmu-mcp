"""Use a NeuralBundle's manifest as its inventory and completion marker."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Window means are always saved for prequant and codevec, even in an IDs-only run.
_OPTIONAL = {
    "prequant_flat.npy": "prequant",
    "window_encoder_mean.npy": "encoder_features",
    "encoder_features_flat.npy": "encoder_features",
    "window_decoder_mean.npy": "decoder_features",
    "decoder_features_flat.npy": "decoder_features",
}


def read_manifest(bundle_dir: Path) -> dict[str, Any]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("NeuralBundle manifest.json must be a JSON object.")
    if manifest.get("schema_version") == "neurotoken_dataset_v1":
        raise ValueError("This is a BrainRosetta dataset. Inspect local sessions, then use "
                         "import_brainrosetta_session or run_multivariable_decoding with cohort.")
    for field in ("files", "representations_saved"):
        if field in manifest and not isinstance(manifest[field], list):
            raise ValueError(f"NeuralBundle manifest.{field} must be an array.")
    return manifest


def resampling_bounds(z, manifest):
    """Read source support, preserving the distinction between a clock and its filter context."""
    if "window_source_times_s" not in z:
        if manifest.get("encoding_context", {}).get("bounds") == "window_source_times_s":
            raise ValueError("Missing window_source_times_s. Re-encode the recording.")
        return None
    bounds = z["window_source_times_s"]
    times = z["source_times_s" if manifest.get("selection") else "window_times_s"]
    if (bounds.shape != times.shape or not np.isfinite(bounds).all() or
            (bounds[:, 0] > times[:, 0]).any() or (bounds[:, 1] < times[:, 1]).any()):
        raise ValueError("Each window_source_times_s interval must cover the corresponding window_times_s.")
    return bounds


def _declared(manifest: dict[str, Any], name: str) -> bool:
    if "files" in manifest and name not in manifest["files"]:
        return False
    if name not in _OPTIONAL:
        return True
    # Historical bundles can have only one of the two declarations.
    if "representations_saved" in manifest:
        return _OPTIONAL[name] in manifest["representations_saved"]
    return "files" in manifest


def bundle_file(bundle_dir: Path, manifest: dict[str, Any], name: str) -> Path:
    if not _declared(manifest, name):
        raise FileNotFoundError(f"{name} not declared in manifest.json. Encode a new bundle with the required features.")
    path = bundle_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Incomplete NeuralBundle: missing {path}.")
    return path


def has_window_features(bundle_dir: Path, manifest: dict[str, Any], stage: str) -> bool:
    name = f"window_{stage}_mean.npy"
    if not _declared(manifest, name):
        return False
    bundle_file(bundle_dir, manifest, name)  # A missing declared tier must not silently change the analysis.
    return True


def has_decoder(bundle_dir: Path, manifest: dict[str, Any] | None = None) -> bool:
    return has_window_features(bundle_dir, read_manifest(bundle_dir) if manifest is None else manifest, "decoder")


def window_side_summary(z, manifest: dict[str, Any]) -> np.ndarray:
    """Return the stored rows of means followed by log1p scales, in slot-major order."""
    if manifest.get("bundle_type") == "brainrosetta_tokens_v1":
        raise ValueError("BrainRosetta imports do not include window side_info.")
    if "fmri" in manifest.get("entry", ""):
        raise ValueError("fMRI uses whole-run normalization maps instead of window side_info.")
    if "window_side_summary" not in z:
        raise ValueError("Missing window_side_summary. Encode a new sensor or behavior bundle.")
    side = z["window_side_summary"]
    labels = np.asarray(manifest.get("row_labels", []))
    rows = manifest.get("n_rows", labels.size)
    if "row_labels" in manifest and (labels.dtype.kind != "U" or labels.shape != (rows,)):
        raise ValueError("Expected one string in row_labels for each row.")
    if (not isinstance(rows, int) or rows <= 0 or side.ndim != 2 or not side.size
            or side.shape[0] != manifest.get("n_windows") or side.shape[1] % (2 * rows)
            or side.dtype.kind != "f" or not np.isfinite(side).all()):
        raise ValueError("Expected finite window_side_summary [windows, 2 × slots × rows].")
    shape = (side.shape[1] // (2 * rows), rows)
    if "window_row_valid" in z and (z["window_row_valid"].shape != (len(side), *shape)
                                   or z["window_row_valid"].dtype.kind != "b"):
        raise ValueError("Expected boolean window_row_valid [windows, slots, rows].")
    if "side_units" in z and (z["side_units"].shape != shape or z["side_units"].dtype.kind != "U"):
        raise ValueError("Expected string side_units [slots, rows].")
    return side


def check_tokenizer(manifest: dict[str, Any], sha256: str) -> None:
    expected = manifest.get("asset_sha256")
    if expected and expected != sha256:
        raise ValueError("Tokenizer asset_sha256 does not match the NeuralBundle. Load the weights used for encoding.")


def _header(z, key, stream):
    """Check the declared length without decompressing token tensors."""
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError(f"Unsupported NumPy header for {key}.")
    shape, fortran, dtype = readers[version](stream)
    if dtype.hasobject or z.zip.getinfo(key + ".npy").file_size != stream.tell() + math.prod(shape) * dtype.itemsize:
        raise ValueError(f"Invalid array size or dtype for {key}.")
    return shape, fortran, dtype


def _assigned_slots(z, shape):
    """Count only sensor positions assigned to an input channel."""
    present = None
    if "side_units" in z.files:
        units = z["side_units"]
        if units.shape != shape or units.dtype.kind != "U":
            raise ValueError("Expected string side_units [slots, rows].")
        present = units != "absent"
    if "channel_slots" in z.files or "channel_rows" in z.files:
        slots, rows = z.get("channel_slots"), z.get("channel_rows")
        if (slots is None or rows is None or slots.ndim != 1 or slots.shape != rows.shape
                or slots.dtype.kind not in "iu" or rows.dtype.kind not in "iu"
                or np.any((slots < 0) | (slots >= shape[0]) | (rows < 0) | (rows >= shape[1]))):
            raise ValueError("Invalid channel_slots or channel_rows for window_row_valid.")
        mapped = np.zeros(shape, bool)
        mapped[slots, rows] = True
        if mapped.sum() != len(rows) or (present is not None and not np.array_equal(mapped, present)):
            raise ValueError("Inconsistent channel mapping for window_row_valid.")
        return mapped
    if present is None and shape[0] == 1:
        return np.ones(shape, bool)
    return present


def _normalization_validity(z, manifest):
    """Count each stored normalization context once, excluding unassigned sensor slots."""
    archive = manifest["bundle_type"] == "brainrosetta_tokens_v1"
    key = "segment_channel_valid" if archive else "window_row_valid"
    if key not in z.files:
        return None
    with z.zip.open(key + ".npy") as stream:
        shape, fortran, dtype = _header(z, key, stream)
        count = manifest.get("n_segments" if archive else "n_windows")
        if (dtype.kind != "b" or len(shape) != (2 if archive else 3)
                or shape[0] != count or min(shape) <= 0):
            raise ValueError(f"Invalid boolean {key} shape or dtype.")
        if not archive and shape[2] != manifest.get("n_rows", shape[2]):
            raise ValueError("window_row_valid disagrees with n_rows.")
        present = np.ones(shape[1:], bool) if archive else _assigned_slots(z, shape[1:])
        if present is None:  # Older multi-slot bundles can lack channel assignments.
            return None
        channels = int(present.sum())
        if not channels or channels != manifest.get("n_channels", channels):
            raise ValueError(f"{key} disagrees with n_channels.")
        present = present.ravel(order="F" if fortran else "C")
        valid = offset = 0
        while chunk := stream.read(1 << 20):
            flags = np.frombuffer(chunk, dtype=bool)
            valid += int(np.count_nonzero(flags))
            if channels < present.size:
                indices = offset + np.flatnonzero(flags)
                cells = indices // count if fortran else indices % present.size
                if not present[cells].all():
                    raise ValueError(f"{key} marks an unassigned slot as valid.")
            offset += len(chunk)
    return dict(source=key, channels=channels, valid=valid, missing=int(count * channels - valid))


def _tokens_per_window(z, manifest):
    n = manifest["n_windows"]
    total = manifest.get("total_tokens")
    if type(total) is not int or total < 0:
        raise ValueError("Expected a non-negative integer total_tokens in manifest.json.")
    offsets = z.get("window_token_offsets")
    if "block_token_offsets" in z.files:
        blocks = z["block_token_offsets"]
        if (blocks.ndim != 2 or len(blocks) != n or blocks.shape[1] < 2 or blocks.dtype.kind not in "iu"
                or blocks.shape[1] - 1 != manifest.get("blocks_per_window", blocks.shape[1] - 1)
                or np.any(blocks[:, 1:] < blocks[:, :-1]) or np.any(blocks[1:, 0] != blocks[:-1, -1])):
            raise ValueError("Invalid block_token_offsets.")
        boundaries = np.append(blocks[:, 0], blocks[-1, -1])
        if offsets is None:
            offsets = boundaries
        elif not np.array_equal(offsets, boundaries):
            raise ValueError("block_token_offsets and window_token_offsets disagree.")
    if (offsets is None or offsets.shape != (n + 1,) or offsets.dtype.kind not in "iu" or offsets[0] != 0
            or offsets[-1] != total or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Expected nondecreasing window_token_offsets from zero to total_tokens.")
    for key in ("ids_flat", "coordinates_flat", "segment_indices_flat"):
        if key not in z.files:
            continue
        with z.zip.open(key + ".npy") as stream:
            shape, _, dtype = _header(z, key, stream)
            if len(shape) != (1 if key == "segment_indices_flat" else 2) or shape[0] != total or dtype.kind not in "iu":
                raise ValueError(f"{key} disagrees with total_tokens or has non-integer values.")
    return np.diff(offsets)


def _describe(z, manifest, times):
    def summary(values):
        return dict(min=values.min().item(), median=float(np.median(values)), max=values.max().item())

    counts = _tokens_per_window(z, manifest)
    times = times.astype(np.float64, copy=False)  # A negative gap means overlap, even on unsigned clocks.
    durations = times[:, 1] - times[:, 0]
    result = dict(tokens_per_window=summary(counts), empty_windows=int(np.sum(counts == 0)),
                  window_duration_s=summary(durations), normalization_validity=_normalization_validity(z, manifest))
    if "channel_names" in z.files:
        names = z["channel_names"]
        if names.ndim != 1 or names.dtype.kind != "U":
            raise ValueError("Expected a vector of channel names.")
        result.update(n_channels=len(names), channel_names=names[:128].tolist(),
                      channel_names_truncated=len(names) > 128)
        if "channel_regions" in z.files:
            regions = np.unique(z["channel_regions"])
            result["region_labels"] = regions[regions != ""][:128].tolist()
    if manifest.get("clock_source", "unknown") not in ("trial_order", "unknown"):
        ends = np.maximum.accumulate(times[:, 1])
        result["window_union_s"] = float(durations[0] + np.minimum(durations[1:], np.diff(ends)).sum())
        result["window_gap_s"] = float(np.maximum(0., times[1:, 0] - ends[:-1]).sum())
    if "segment_indices_flat" in z.files or manifest.get("n_segments"):
        segments = z.get("segment_times_s")
        if (segments is None or segments.shape != (manifest.get("n_segments"), 2) or not len(segments)
                or segments.dtype.kind not in "iuf" or not np.isfinite(segments).all()
                or np.any(segments[:, 1] <= segments[:, 0])):
            raise ValueError("Expected one finite segment_times_s interval per stored encoding segment.")
        if "segment_indices_flat" not in z.files:
            raise ValueError("Missing segment_indices_flat for the stored encoding segments.")
        result["stored_segment_duration_s"] = summary(segments[:, 1] - segments[:, 0])
    if "/fmri_" in manifest["entry"]:
        voxels = manifest.get("brain_mask_voxels")
        if voxels is not None:
            if type(voxels) is not int or voxels <= 0:
                raise ValueError("Expected a positive integer brain_mask_voxels.")
            result["brain_mask_voxels"] = voxels
        if "run_shape" in manifest and "tr_s" in manifest:
            shape, tr = manifest["run_shape"], manifest["tr_s"]
            if (not isinstance(shape, list) or len(shape) != 4 or any(type(d) is not int or d <= 0 for d in shape)
                    or type(tr) not in (float, int) or not math.isfinite(tr) or tr <= 0):
                raise ValueError("Expected a positive fMRI run duration from run_shape and tr_s.")
            if voxels and voxels > math.prod(shape[1:]):
                raise ValueError("brain_mask_voxels exceeds the run volume.")
            result["run_duration_s"] = shape[0] * tr
    return result


def inspect_bundle(bundle_dir: str | Path, *, describe: bool = False) -> dict[str, Any]:
    """Read the inventory and optionally summarize window coverage and normalization masks."""
    root = Path(bundle_dir).expanduser().resolve()
    manifest = read_manifest(root)
    if manifest.get("bundle_type") not in ("brainmu_neural_bundle_v1", "brainrosetta_tokens_v1"):
        raise ValueError("Expected an encoded or imported NeuralBundle directory with manifest.json.")
    archive = manifest["bundle_type"] == "brainrosetta_tokens_v1"
    clock = manifest.get("clock_source", "unknown")
    info = {key: manifest[key] for key in (
        "bundle_type", "entry", "total_tokens", "n_windows", "asset_sha256", "patch_shape",
        "grid_shape", "selected_rate_hz", "session_id", "subject_id", "splits", "observation_unit",
        "event_type", "target_kind", "n_samples", "n_segments", "space", "encoding_context", "event_target_split",
        "incomplete_windows", "warnings", "source_sha256", "normalization_scope",
        "effective_window_s", "effective_stride_s", "n_partial_windows",
    ) if key in manifest}
    info.update(bundle_dir=str(root), clock_source=clock, status="ok")
    with np.load(bundle_file(root, manifest, "tokens_and_side.npz"), allow_pickle=False) as z:
        if not {"ids_flat", "coordinates_flat", "window_times_s"}.issubset(z.files):
            raise ValueError("Incomplete bundle. Check the IDs, coordinates and window times.")
        times = z["window_times_s"]
        if (times.shape != (info["n_windows"], 2) or not len(times) or not np.isfinite(times).all()
                or np.any(times[:, 1] <= times[:, 0])):
            raise ValueError("Expected one increasing, finite interval per window.")
        source = resampling_bounds(z, manifest)
        order = np.argsort(times[:, 0])
        times = times[order]
        if clock not in ("trial_order", "unknown"):
            info["time_span_s"] = [float(times[0, 0]), float(times[:, 1].max())]
            info["windows_overlapping_earlier"] = int(
                np.sum(times[1:, 0] < np.maximum.accumulate(times[:-1, 1]) - 1e-9)
            )
        info["has_trial_ids"] = "window_trial_id" in z.files
        if info["has_trial_ids"]:
            ids = z["window_trial_id"]
            info["trial_id_examples"] = ids[:5].astype(str).tolist()
            info["distinct_trial_ids"] = len(np.unique(ids))
        if "window_sample_id" in z.files:
            info["n_samples"] = len(np.unique(z["window_sample_id"]))
        if archive and "codebook_normalized" not in z.files:
            raise ValueError("Missing codebook in imported bundle.")
        info["token_representations"] = ["ids", "codevec"]
        if not archive:
            bundle_file(root, manifest, "codevec_flat.npy")
            for name in ("encoder_features", "prequant", "decoder_features"):
                filename = f"{name}_flat.npy"
                if _declared(manifest, filename):
                    bundle_file(root, manifest, filename)
                    info["token_representations"].append(name)
        info["window_features"] = [
            name for name in ("encoder", "prequant", "codevec", "decoder")
            if _declared(manifest, f"window_{name}_mean.npy") and (root / f"window_{name}_mean.npy").is_file()
        ]
        if "segment_indices_flat" in z.files:
            info["normalization"] = dict(representation="segment_stats", scope="source encoding segment",
                                         mapping="segment_indices", bounds="segment_times_s",
                                         readouts=["segment_mean", "segment_scale", "segment_log_scale", "segment_stats"])
        elif "/fmri_" in manifest["entry"]:
            info["normalization"] = dict(scope="whole run")
        elif "window_side_summary" in z.files and ("side_units" in z.files or manifest.get("n_rows", 0) > 0):
            info["normalization"] = dict(representation="side_info", scope="whole encoding window",
                                         mapping="source_window_indices",
                                         bounds="window_source_times_s" if source is not None else "window_times_s",
                                         readouts=["window_mean", "window_log_scale", "side_info"])
        else:
            info["normalization"] = dict(scope="unknown")
        if "event_targets.npz" in manifest.get("files", []):
            info["event_targets_npz_path"] = str(bundle_file(root, manifest, "event_targets.npz"))
        if describe:
            info["description"] = _describe(z, manifest, times)
    return info
