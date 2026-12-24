"""Joint reconstruction from dynamic and static fMRI token IDs on the source grid."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import brainmu_tokenizer_v2 as bt
import numpy as np
import torch
from brainmu_tokenizer_v2 import preprocess as pp

from ..array_io import open_npz
from ..representations.bundle import bundle_file, check_tokenizer, read_manifest
from ..representations.spatial import volume_geometry
from .runtime import ModelRuntime, get_runtime
from .volume import VolumeRun


def joint_metadata(volume: VolumeRun) -> dict:
    """Identify the actual source run and retain only the four intensity scalars."""
    run, stats = volume.run, volume.stats
    digest = hashlib.sha256(run.dtype.str.encode("ascii"))
    # Hash in logical frame order, independent of NPZ member order and frame selection.
    for frame in run:
        digest.update(np.ascontiguousarray(frame))
    excerpt = {}
    if getattr(volume, "frame_indices", None) is not None:
        # No full raw run is available. Bind the excerpt to its exact maps and source indices.
        excerpt["frame_indices"] = volume.frame_indices.tolist()
        digest.update(b"indexed-frames")
        for a in (volume.frame_indices, stats.mean_volume, stats.std_volume, stats.brain_mask):
            digest.update(a.dtype.str.encode("ascii"))
            digest.update(np.ascontiguousarray(a))
    return {
        **excerpt,
        "run_sha256": digest.hexdigest(),
        "fmri_normalization": {
            "global_mean": float(stats.global_mean),
            "global_std": float(stats.global_std),
            "std_floor": float(stats.std_floor),
            "median_std": max(float(np.median(stats.std_volume[stats.brain_mask])), float(stats.std_floor)),
        },
    }


def _match_runs(dynamic, static):
    if dynamic.get("entry") not in ("human/fmri_dynamic", "monkey/fmri_dynamic") or (
        static.get("entry") != dynamic["entry"].replace("_dynamic", "_static")
    ):
        raise ValueError("Expected dynamic and static fMRI bundles of the same species, in that order.")
    for field in ("run_sha256", "asset_sha256", "run_shape", "tr_s", "t_start_s", "fmri_normalization",
                  "volume_placement", "normalization_scope", "brain_mask_voxels"):
        if field not in dynamic or field not in static:
            raise ValueError(f"Missing {field}. Re-encode both fMRI bundles from the same run or excerpt.")
        if dynamic[field] != static[field]:
            raise ValueError(f"Different {field} between dynamic and static fMRI bundles.")
    if (not dynamic["asset_sha256"] or not dynamic["run_sha256"] or dynamic["normalization_scope"] != "whole_run"
            or not np.isfinite(dynamic["tr_s"]) or dynamic["tr_s"] <= 0 or not np.isfinite(dynamic["t_start_s"])):
        raise ValueError("Expected whole-run normalization, valid hashes and finite fMRI timing.")
    if dynamic.get("frame_indices") != static.get("frame_indices"):
        raise ValueError("Different source frame_indices between fMRI bundles.")
    if dynamic.get("space") != static.get("space") or not np.array_equal(dynamic.get("affine"), static.get("affine")):
        raise ValueError("Different affine or space between fMRI bundles.")
    _check_scales(dynamic["fmri_normalization"])


def _check_scales(stats):
    fields = ("global_mean", "global_std", "std_floor", "median_std")
    if (not isinstance(stats, dict)
            or not all(type(stats.get(k)) in (float, int) and np.isfinite(stats[k]) for k in fields)
            or stats["global_std"] < 0 or not stats["median_std"] >= stats["std_floor"] > 0):
        raise ValueError("Invalid fMRI intensity normalization.")


def _frame_order(manifest, data):
    pairs = data["frame_pairs"]
    length = manifest["run_shape"][0]
    if pairs.dtype.kind not in "iu" or pairs.shape != (manifest["n_windows"], 2) or not len(pairs):
        raise ValueError("Expected integer frame_pairs [W, 2].")
    order = pairs[:, 0].argsort()
    start, stop = pairs[order].T
    if manifest["entry"].endswith("_static"):
        if not np.array_equal(pairs, [[0, length]]):
            raise ValueError("Static fMRI must cover the complete run.")
    elif "frame_indices" in manifest:
        ids = np.asarray(manifest["frame_indices"])
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids[0] < 0 or ids[-1] >= length
                or (ids[1:] <= ids[:-1]).any() or (stop <= start).any() or (stop - start > 2).any()
                or not np.array_equal(np.concatenate([np.arange(i, j) for i, j in zip(start, stop)]), ids)):
            raise ValueError("Dynamic frame_pairs must cover exactly the recorded frame_indices.")
    elif (start[0] != 0 or stop[-1] != length or not np.array_equal(stop[:-1], start[1:])
          or (stop <= start).any() or (stop - start > 2).any()):
        raise ValueError("Dynamic frame_pairs must cover every frame exactly once. Re-encode the complete run.")
    times = data["window_times_s"]
    expected = manifest["t_start_s"] + pairs * manifest["tr_s"]
    if times.shape != pairs.shape or not np.allclose(times, expected, atol=1e-6, rtol=0):
        raise ValueError("window_times_s disagrees with frame_pairs and the recording clock.")
    return order


def _cells(entry, mask):
    grid = tuple(n // w for n, w in zip(entry.canvas, entry.patch))
    shape = tuple(n for pair in zip(grid[1:], entry.patch[1:]) for n in pair)
    return mask.reshape(shape).any(axis=(1, 3, 5)).reshape(grid)


def _check_ids(ids):
    if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= bt.CODEBOOK_SIZE).any():
        raise ValueError("Invalid fMRI token IDs.")


def _bundle_ids(manifest, data, entry, canvas):
    occupied = _cells(entry, canvas)
    coords = np.argwhere(occupied)
    count, n = len(coords), manifest["n_windows"]
    ids, masks = data["ids_flat"], data["token_masks"]
    _check_ids(ids)
    if (manifest["blocks_per_window"] != 1 or manifest["total_tokens"] != n * count
            or tuple(data["grid_shape"]) != occupied.shape or tuple(manifest["grid_shape"]) != occupied.shape
            or tuple(manifest["patch_shape"]) != tuple(entry.patch)
            or not np.array_equal(data["window_token_offsets"], np.arange(n + 1) * count)
            or ids.shape != (n * count, bt.N_CODEBOOKS)
            or masks.shape != (n, 1, occupied.size) or not (masks[:, 0] == occupied.ravel()).all()
            or data["coordinates_flat"].shape != (n * count, occupied.ndim)
            or not (data["coordinates_flat"].reshape(n, count, -1) == coords).all()):
        raise ValueError(f"Inconsistent token grid, mask or IDs in {entry.key} bundle.")
    return ids.reshape(n, count, bt.N_CODEBOOKS)


def _decode(tok, key, ids, canvas, lengths, order):
    """Each active spatial patch has one token per window, including a short tail."""
    entry = tok.entry(key)
    occupied = _cells(entry, canvas)
    token_mask = torch.from_numpy(occupied.ravel())
    coordinates = torch.from_numpy(np.argwhere(occupied))
    # The BrainToken decoder uses IDs only. No pre-quantization features are loaded.
    dummy = torch.empty((len(coordinates), 64))
    mask = np.broadcast_to(canvas, (entry.in_channels, *entry.canvas)).copy()
    short = mask.copy()
    short[:, 1:] = False
    size = 4 if str(tok.device).startswith("cuda") else 2
    for i in range(0, len(order), size):
        encoded, observed = [], []
        for w in order[i:i + size]:
            block = torch.tensor(ids[w], dtype=torch.long)
            encoded.append(bt.Encoded(key, block, token_mask, occupied.shape, coordinates, dummy))
            observed.append(mask if lengths[w] == entry.canvas[0] else short)
        decoded = tok.decode(encoded, masks=observed)
        if len(decoded) != len(encoded):
            raise ValueError("Tokenizer returned a different number of fMRI windows.")
        yield from decoded


def _restore_maps(decoded, mask, stats):
    # prepare_volume clips the target log ratio. The inverse estimates the
    # scale from the decoded ratio, losing any variation past those limits.
    mean_z, log_std = decoded[:, 0, mask].astype(np.float64)
    mean = stats["global_mean"] + max(stats["global_std"], 1e-6) * mean_z
    scale = np.maximum(stats["std_floor"], stats["median_std"] * np.exp(log_std))
    return mean, scale


def _output_path(path):
    out = Path(path).expanduser().resolve()
    if out.suffix != ".npz" or out.exists():
        raise ValueError("Choose a new .npz output path for reconstructed fMRI.")
    return out


def _write_run(out, key, frames, lengths, order, maps, canvas, support, side):
    # Placement translates axes without permuting voxels. Boolean indexing thus
    # visits exactly the same foreground in source and canvas order.
    mean, scale = maps
    out.parent.mkdir(parents=True, exist_ok=True)
    shape = (int(sum(lengths)), *support.shape)
    with out.open("xb") as file:
        try:
            with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                with archive.open(key + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array_header_2_0(
                        member, dict(descr=np.dtype("float32").str, fortran_order=False, shape=shape)
                    )
                    frame = np.zeros(support.shape, np.float32)
                    for w, decoded in zip(order, frames, strict=True):
                        if decoded.shape[1] < lengths[w]:
                            raise ValueError("Incomplete decoded fMRI window.")
                        for z in decoded[0, :lengths[w]]:
                            frame[support] = mean + scale * z[canvas]
                            if not np.isfinite(frame).all():
                                raise ValueError("Non-finite reconstructed fMRI values.")
                            member.write(memoryview(frame).cast("B"))
                for name, value in side.items():
                    with archive.open(name + ".npy", "w") as member:
                        np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
        except BaseException:
            out.unlink(missing_ok=True)
            raise


def reconstruct_fmri(
    dynamic_bundle_dir: str | Path,
    static_bundle_dir: str | Path,
    output_npz_path: str | Path,
    *,
    runtime: ModelRuntime | None = None,
) -> dict:
    """Reconstruct BOLD from paired IDs. Background is zero, with brain_mask marking valid voxels."""
    ddir = Path(dynamic_bundle_dir).expanduser().resolve()
    sdir = Path(static_bundle_dir).expanduser().resolve()
    out = _output_path(output_npz_path)
    dynamic, static = read_manifest(ddir), read_manifest(sdir)
    _match_runs(dynamic, static)
    with (open_npz(bundle_file(ddir, dynamic, "tokens_and_side.npz")) as d,
          open_npz(bundle_file(sdir, static, "tokens_and_side.npz")) as s):
        shape = tuple(dynamic["run_shape"])
        brain = d["brain_mask"]
        if (len(shape) != 4 or shape[0] <= 0 or brain.shape != shape[1:] or brain.dtype != bool
                or not np.array_equal(brain, s["brain_mask"]) or not brain.any()
                or brain.sum() != dynamic["brain_mask_voxels"]):
            raise ValueError("Inconsistent fMRI brain mask or run shape.")
        order = _frame_order(dynamic, d)
        _frame_order(static, s)
        rt = runtime or get_runtime()
        with rt.lock, torch.no_grad():
            tok = rt.get_tokenizer(dynamic["entry"])
            check_tokenizer(dynamic, tok.sha256)
            entry = tok.entry(dynamic["entry"])
            geometry = volume_geometry(dynamic, entry)
            if geometry:
                geometry["template_affine_checked"] = all(
                    m.get("template_affine_checked") is True for m in (dynamic, static)
                )
            canvas = np.zeros(entry.canvas[1:], bool)
            src, dst = pp._placement(brain, canvas.shape)
            for name, slices in (("source", src), ("destination", dst)):
                if dynamic["volume_placement"][name] != [[v.start, v.stop] for v in slices]:
                    raise ValueError("volume_placement differs from the run brain mask.")
            canvas[dst] = brain[src]
            static_ids = _bundle_ids(static, s, tok.entry(static["entry"]), canvas)
            ids = _bundle_ids(dynamic, d, entry, canvas)
            decoded = next(_decode(tok, static["entry"], static_ids, canvas, [1], [0]))
            maps = _restore_maps(decoded, canvas, dynamic["fmri_normalization"])
            lengths = np.diff(d["frame_pairs"], axis=1).ravel().astype(np.int64)
            frames = _decode(tok, dynamic["entry"], ids, canvas, lengths, order)
            side = {k: dynamic[k] for k in ("tr_s", "t_start_s", "run_sha256", "asset_sha256")}
            side["time_origin_source"] = dynamic.get("time_origin_source", "unknown")
            key = "run"
            if "frame_indices" in dynamic:
                key = "frames"
                side.update(frame_indices=dynamic["frame_indices"], n_frames=shape[0])
            metadata = dict(side, brain_mask=brain, frame_pairs=d["frame_pairs"][order], **geometry)
            _write_run(out, key, frames, lengths, order, maps, canvas, brain, metadata)
    return {"status": "ok", "output_npz_path": str(out), "run_shape": list(shape),
            "output_key": key, "output_shape": [int(sum(lengths)), *shape[1:]],
            "brain_mask_voxels": int(brain.sum()), **side, **geometry}


def reconstruct_fmri_patches(
    dynamic_ids, static_ids, token_timestamps_s, *, sample_start_s, n_frames, token_info,
    weights_sha256, output_npz_path, runtime: ModelRuntime | None = None,
) -> dict:
    """Reconstruct one BrainRosetta sample. Only patch occupancy is available on this route."""
    out = _output_path(output_npz_path)
    key = token_info["tokenizer_entry"]
    static = token_info["static_stats"]
    if (key not in ("human/fmri_dynamic", "monkey/fmri_dynamic")
            or static["tokenizer_entry"] != key.replace("_dynamic", "_static") or not weights_sha256):
        raise ValueError("Expected matched fMRI entries and the source tokenizer weight hash.")
    if (token_info["token_timestamps"]["interval"] != "closed_[first_sample_time_s,last_sample_time_s]"
            or static["slots"] != ["mean_map", "log_sigma_map"]):
        raise ValueError("Expected closed fMRI frame timestamps and static mean/log-sigma maps.")
    tr = float(token_info["tr_s"])
    if (not isinstance(n_frames, (int, np.integer)) or n_frames < 1
            or not np.isfinite(tr) or tr <= 0 or not np.isfinite(sample_start_s)):
        raise ValueError("Invalid fMRI frame count, sample origin or TR.")
    n_frames = int(n_frames)
    times = np.asarray(token_timestamps_s, np.float64)
    n = (n_frames + 1) // 2
    # The final time is the last frame timestamp, not the next interval edge.
    if times.shape != (n, 2) or not np.isfinite(times).all():
        raise ValueError("Expected one closed pair of frame timestamps per dynamic fMRI token time.")
    frame_times = times.ravel()[:n_frames]
    expected = frame_times[0] + np.minimum(np.arange(n * 2), n_frames - 1) * tr
    if not np.allclose(times.ravel(), expected, atol=1e-5, rtol=0):
        raise ValueError("fMRI token timestamps disagree with the frame count and TR.")
    stats = dict(static["normalization"], median_std=static["normalization"]["std_median"])
    _check_scales(stats)
    x, s = np.asarray(dynamic_ids), np.asarray(static_ids)
    _check_ids(x)
    _check_ids(s)
    rt = runtime or get_runtime()
    with rt.lock, torch.no_grad():
        tok = rt.get_tokenizer(key)
        check_tokenizer({"asset_sha256": weights_sha256}, tok.sha256)
        entry = tok.entry(key)
        grid = tuple(a // b for a, b in zip(entry.canvas[1:], entry.patch[1:]))
        if s.shape != (*grid, bt.N_CODEBOOKS) or x.shape != (*grid, n, bt.N_CODEBOOKS):
            raise ValueError("Expected static [X,Y,Z,8] and dynamic [X,Y,Z,time,8] fMRI IDs in patch coordinates.")
        crop = np.asarray(token_info["center_crop_slices"])
        shape = np.asarray(token_info["source_volume_shape"])
        if (crop.shape != (3, 2) or crop.dtype.kind not in "iu" or shape.shape != (3,) or shape.dtype.kind not in "iu"
                or (crop[:, 0] < 0).any() or (crop[:, 1] > shape).any()
                or not np.array_equal(crop[:, 1] - crop[:, 0], entry.canvas[1:])):
            raise ValueError("Invalid source crop for the fMRI tokenizer canvas.")
        # A zero is a valid codebook ID. Infer padding only when the entire
        # eight-code tuple and declared active cell count agree across all times.
        active = (s != 0).any(axis=-1)
        if (not active.any() or active.sum() != static["active_brain_cells"]
                or not ((x != 0).any(axis=-1) == active[..., None]).all()):
            raise ValueError("Ambiguous or inconsistent active fMRI patch support.")
        canvas = np.kron(active, np.ones(entry.patch[1:], dtype=bool))
        decoded = next(_decode(tok, static["tokenizer_entry"], s[active][None], canvas, [1], [0]))
        maps = _restore_maps(decoded, canvas, stats)
        lengths = np.minimum(2, n_frames - 2 * np.arange(n))
        frames = _decode(tok, key, x[active].transpose(1, 0, 2), canvas, lengths, range(n))
        side = dict(support="patch_only", asset_sha256=weights_sha256, tr_s=tr, center_crop_slices=crop.tolist(),
                    source_volume_shape=shape.tolist(), patch_size=list(entry.patch[1:]))
        _write_run(out, "cropped_run", frames, lengths, range(n), maps, canvas, canvas,
                   dict(side, patch_mask=active, frame_times_s=frame_times + sample_start_s))
    return {"status": "ok", "output_npz_path": str(out), "cropped_run_shape": [n_frames, *canvas.shape],
            "active_patches": int(active.sum()), **side}
