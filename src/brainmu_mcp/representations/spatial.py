"""Map source sensors and voxels to observed tokenizer patches."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _text(z, key):
    value = np.asarray(z.get(key, ""))
    if value.ndim or value.dtype.kind != "U" or not str(value).strip():
        raise ValueError(f"Provide a non-empty string {key}.")
    return str(value).strip()


def affine_mm(value):
    a = np.asarray(value, dtype=np.float64)
    if (a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1])
            or np.linalg.matrix_rank(a[:3, :3]) < 3):
        raise ValueError("Expected an invertible 4x4 voxel-to-world affine in mm.")
    return a


def volume_geometry(z, entry):
    if not any(k in z for k in ("affine", "template_affine", "space")):
        return {}
    if "affine" not in z:
        raise ValueError("Include the run affine with its space and optional template_affine.")
    a = affine_mm(z["affine"])
    step = 2 if entry.key.startswith("human/") else 1
    if not np.allclose(a[:3, :3], np.eye(3) * step, rtol=0, atol=1e-4):
        raise ValueError(f"Expected the registered RAS template affine at {step} mm resolution.")
    if "template_affine" in z and not np.allclose(a, affine_mm(z["template_affine"]), rtol=0, atol=1e-4):
        raise ValueError("template_affine differs from the run affine. Register the template mask to the run grid.")
    geometry = {"affine": a.tolist(), "xyz_unit": "mm", "template_affine_checked": "template_affine" in z}
    if "space" in z:
        geometry["space"] = _text(z, "space")
    return geometry


def sensor_geometry(z, mapping, positions):
    """Keep channel identity even when multiple channels share one tokenizer row."""
    row = {p: i for i, p in enumerate(positions)}
    arrays = {
        "channel_names": np.asarray([g.channel_names[i] if g.channel_names else str(i)
                                     for g, i, _, _ in mapping]),
        "channel_groups": np.asarray([g.name for g, *_ in mapping]),
        "channel_rows": np.asarray([row[p] for *_, p in mapping], dtype=np.int32),
        "channel_slots": np.asarray([s for _, _, s, _ in mapping], dtype=np.int32),
    }
    if len(set(zip(arrays["channel_rows"], arrays["channel_slots"]))) != len(mapping):
        raise ValueError("Duplicate channel position and slot. Give each channel a distinct position within its slot.")
    multi = "groups" in z
    groups = {g.name: g for g, *_ in mapping}
    extra = {}
    for field in ("channel_regions", "channel_xyz"):
        keys = [f"{field}_{g}" if multi else field for g in groups]
        if not any(key in z for key in keys):
            if multi and field in z:
                raise ValueError(f"Supply {field}_<group> for each sensor group.")
            continue
        parts = []
        for key, g in zip(keys, groups.values()):
            n = g.data.shape[0]
            part = np.asarray(z.get(key))
            if field == "channel_regions":
                if part.shape != (n,) or part.dtype.kind != "U":
                    raise ValueError(f"{key} must be a string array with one label per channel. Use '' for unknown.")
            else:
                if part.shape != (n, 3) or part.dtype.kind not in "iuf" or not np.isfinite(part).all():
                    raise ValueError(f"{key} must contain finite [C, 3] sensor coordinates.")
                extra = {"space": _text(z, "space"), "xyz_unit": _text(z, "xyz_unit")}
                if extra["xyz_unit"] not in ("m", "cm", "mm"):
                    raise ValueError("xyz_unit must be m, cm or mm.")
            parts.append(part)
        arrays[field] = np.concatenate(parts)
    extra["n_channels"] = len(mapping)
    if "channel_regions" in arrays:
        labels = np.unique(arrays["channel_regions"])
        extra["region_labels"] = labels[labels != ""].tolist()
    return extra, arrays


def observed_sensors(mask, coords, patch):
    """Pack one bit per (slot, row in patch), avoiding the padded canvas on retrieval."""
    height, width = patch
    slots, rows, samples = mask.shape
    patches = mask.reshape(slots, rows // height, height, samples // width, width)
    bits = patches.transpose(1, 3, 0, 2, 4)[tuple(coords.T)].any(axis=-1)
    return np.packbits(bits.reshape(len(coords), slots * height), axis=1)


def _match(labels, names, field):
    unknown = set(names) - set(labels)
    if not names or unknown or "" in names:
        available = list(dict.fromkeys(str(value) for value in labels if value))
        raise ValueError(f"Unknown or empty {field}: {sorted(unknown)}. Available {field} "
                         f"(first {min(len(available), 32)} of {len(available)}): {available[:32]}. "
                         "Check inspect_neural_bundle(describe=true) or tokens_and_side.npz.")
    return np.isin(labels, names)


def sensor_matches(z, manifest, coords, blocks, *, channels=None, regions=None):
    if "token_sensor_bits" not in z or "channel_rows" not in z:
        raise ValueError("Sensor selection requires a grid bundle encoded with channel metadata. Re-encode this input.")
    rows = z["channel_rows"]
    keep = np.ones(len(rows), bool)
    if channels is not None:
        keep &= _match(z["channel_names"], channels, "channels")
    if regions is not None:
        if "channel_regions" not in z:
            raise ValueError("Region selection requires explicit channel_regions at encoding.")
        keep &= _match(z["channel_regions"], regions, "regions")
    h = manifest["patch_shape"][0]
    row_cells = manifest["grid_shape"][0]
    bits = z["token_sensor_bits"]
    wanted = np.zeros((manifest["blocks_per_window"] * row_cells, bits.shape[1] * 8), bool)
    wanted[rows[keep] // h, z["channel_slots"][keep] * h + rows[keep] % h] = True
    cells = blocks * row_cells + coords[:, 0]
    return np.any(bits & np.packbits(wanted, axis=1)[cells], axis=1)


def _read_roi(roi_npz_path, manifest, shape):
    with np.load(Path(roi_npz_path).expanduser(), allow_pickle=False) as roi:
        if _text(roi, "space") != manifest["space"] or not np.allclose(
                affine_mm(roi["affine"]), manifest["affine"], rtol=0, atol=1e-4):
            raise ValueError("ROI space or affine differs from the run. Register the ROI to the run grid first.")
        mask = roi["roi_mask"]
    if mask.shape != shape or mask.dtype.kind not in "biuf" or not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"roi_mask must be binary with shape {shape} in source voxel order.")
    return mask.astype(bool)


def volume_overlap(z, manifest, coords, roi_npz_path, support_npz_path=None):
    if "affine" not in manifest or "space" not in manifest or "brain_mask" not in z:
        raise ValueError("ROI selection needs fMRI encoded with its affine and space. Re-encode with both fields.")
    brain = z["brain_mask"]
    mask = _read_roi(roi_npz_path, manifest, brain.shape)
    support = _read_roi(support_npz_path, manifest, brain.shape) if support_npz_path else brain
    placement = manifest["volume_placement"]
    src, dst = (tuple(slice(*s) for s in placement[k]) for k in ("source", "destination"))
    grid = manifest["grid_shape"][1:]
    patch = manifest["patch_shape"][1:]

    def counts(values):
        canvas = np.zeros(np.multiply(grid, patch), bool)
        canvas[dst] = values[src]
        folded = canvas.reshape(tuple(n for pair in zip(grid, patch) for n in pair))
        return folded.sum(axis=(1, 3, 5), dtype=np.int32)

    inside = counts(brain & mask & support)
    valid = counts(brain)
    pos = tuple(coords[:, 1:].T)
    return inside[pos], valid[pos], {
        "space": manifest["space"], "roi_voxels": int(mask.sum()), "observed_roi_voxels": int(inside.sum()),
        "support_voxels": int(support.sum()), "overlapping_patches": int((inside > 0).sum()),
        "valid_voxels_in_overlapping_patches": int(valid[inside > 0].sum()),
    }
