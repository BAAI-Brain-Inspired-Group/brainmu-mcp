from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal as sp_signal

from .. import _braintoken as bt
from .._braintoken import preprocess as pp
from ..analysis.preprocessing import EEG_PHYSIOLOGICAL_BANDS
from ..array_io import BundleWriter, open_npz
from ..plot_style import PALETTE, apply_pub_style, despine
from ..representations.bundle import bundle_file, check_tokenizer, read_manifest
from ..representations.spatial import observed_sensors
from .runtime import ModelRuntime, get_runtime
from .validator import validate_prepared_npz
from .windows import WindowPlan, plan_windows


def _signal_sha256(source):
    """Identify the signal, channel order and clock independently of the NPZ container."""
    keys = {"data", "unit", "fs", "group", "groups", "variable", "timestamps_s", "t_start_s", "t_end_s",
            "window_times_s", "trial_id", "bin_size_s"}
    suffixes = [f"_{name}" for name in source["groups"].reshape(-1)] if "groups" in source else [""]
    for suffix in suffixes:
        keys.update(key + suffix for key in ("data", "fs", "unit", "channel_names", "slots", "positions", "bin_size"))
    digest = hashlib.sha256()
    for key in sorted(keys.intersection(source)):
        value = source[key]
        digest.update(json.dumps([key, value.dtype.str, value.shape]).encode())
        # Read in logical row order with bounded scratch space for Fortran-order recordings.
        for part in np.nditer(value, order="C", flags=["external_loop", "buffered", "zerosize_ok"],
                              op_flags=["readonly", "contig"], buffersize=1 << 18):
            digest.update(part)
    return digest.hexdigest()


def _batches(plan: WindowPlan, batch_size: int):
    """Keep the original flat block order, including windows crossing batch boundaries."""
    batch = []
    for w in range(len(plan.times)):
        blocks = plan.prepare(w)
        for b, block in enumerate(blocks):
            batch.append((w, b, len(blocks), block))
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _prefetch(batches):
    """One CPU producer, at most one pending batch, no concurrent model access."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, batches, None)
        while (batch := pending.result()) is not None:
            pending = worker.submit(next, batches, None)
            yield batch


def _encode_with_hidden(tok: bt.Tokenizer, windows: list[pp.Prepared]):
    """Save the final normalized encoder states before BrainToken projects them to 64 dimensions."""
    hidden = []
    # The caller holds the runtime lock. Remove the hook even if encoding fails.
    with tok.model.quant_proj.register_forward_pre_hook(lambda _, args: hidden.append(args[0].detach())):
        encoded = tok.encode(windows)
    if len(hidden) != len(encoded) or any(len(h) != e.n_tokens for h, e in zip(hidden, encoded)):
        raise ValueError("Encoder states do not align with the returned tokens.")
    return encoded, hidden


def _encode_batches(tok, key, plan, writer, reps, strict):
    entry = tok.entry(key)
    n_windows = len(plan.times)
    active_rows = max(1, len(plan.rows))
    offsets = None
    cursor = 0
    # Continuous grids also need resampling workspace. Preserve the original
    # decoder batch shape because it can affect floating-point results.
    size = 4 if plan.continuous_grid and "decoder_features" not in reps else 16
    batches = _batches(plan, 1 if strict else size)
    if str(tok.device).startswith("cuda") and n_windows > size:
        batches = _prefetch(batches)

    for batch in batches:
        windows = [item[3] for item in batch]
        if "encoder_features" in reps:
            encoded, hidden = _encode_with_hidden(tok, windows)
        else:
            encoded = tok.encode(windows)
        if len(encoded) != len(batch):
            raise ValueError("Tokenizer returned a different number of blocks than requested.")
        if offsets is None:
            n_blocks = batch[0][2]
            grid = tuple(int(x) for x in encoded[0].grid)
            offsets = np.zeros((n_windows, n_blocks + 1), dtype=np.int64)
            rate = float(batch[0][3].rate_hz)
            patch = entry.patch[-1] if entry.layout == "grid_2d" else entry.patch[0]
            step = float(patch) / rate
            static = entry.layout == "volume_4d" and entry.representation == "static"
            if static:
                step = float(plan.times[0, 1] - plan.times[0, 0])
            if entry.layout == "volume_4d":
                # Needed to place decoded voxels back on the input template.
                plan.extra["volume_placement"] = batch[0][3].extra["volume_placement"]

        # One transfer and codebook lookup per batch, keeping FP32 encoding
        # and the decoder's original batch composition unchanged.
        ids = torch.cat([e.ids for e in encoded])
        code = tok.codebook_vectors(ids).cpu().numpy()
        coords = torch.cat([e.coordinates for e in encoded]).cpu().numpy().astype(np.int32, copy=False)
        pre = torch.cat([e.prequant for e in encoded]).detach().cpu().numpy()
        masks = torch.stack([e.token_mask for e in encoded]).cpu().numpy()
        vectors = {"prequant": pre, "codevec": code}
        if "encoder_features" in reps:
            vectors["encoder"] = torch.cat(hidden).cpu().numpy()
        if "decoder_features" in reps:
            vectors["decoder"] = torch.cat(tok.decoder_features(encoded, stage="decoder")).cpu().numpy()
        for name in ("encoder", "decoder"):
            if name in vectors:
                writer.append(f"{name}_features_flat.npy", vectors[name])
        writer.append("ids_flat", ids.cpu().numpy().astype(np.int64, copy=False))
        writer.append("coordinates_flat", coords)
        writer.append("codevec_flat.npy", code)
        if "prequant" in reps:
            writer.append("prequant_flat.npy", pre)

        pos = 0
        for i, ((w, b, count, block), enc) in enumerate(zip(batch, encoded)):
            if count != n_blocks or tuple(enc.grid) != grid:
                raise ValueError(f"Window {w} has an inconsistent block count or token grid.")
            if b == 0:
                offsets[w, 0] = cursor
                side = np.zeros((2, entry.in_channels, active_rows), dtype=np.float32)
                valid_rows = np.zeros(side.shape[1:], dtype=bool)
                if w == 0:
                    units = [[] for _ in range(entry.in_channels)]
                obs, tokens, scales, shifts = [], [], [], []
                features = {name: [] for name in vectors}
            rows = slice(pos, pos + len(enc.ids))
            for name, values in vectors.items():
                features[name].append(values[rows])
            col = -1 if entry.layout == "grid_2d" else 0
            writer.append("token_times_s_flat", plan.token_times(w, coords[rows, col], patch, step))
            if "channel_rows" in plan.arrays:
                writer.append("token_sensor_bits", observed_sensors(block.mask, coords[rows], entry.patch))
            tokens.append(masks[i])
            obs.append(block.mask)
            if block.physical_scale is not None:
                scales.append(block.physical_scale)
                shifts.append(block.physical_offset)
                n = len(block.rows)
                region = slice(block.row_offset, block.row_offset + n)
                side[0, :, region] = block.window["window_mean"][:, :n, 0]
                side[1, :, region] = np.log1p(np.abs(block.window["window_scale"][:, :n, 0]))
                valid_rows[:, region] = block.window["window_row_valid"][:, :n]
                if w == 0:
                    for slot, names in zip(units, block.physical_units, strict=True):
                        slot.extend(names[:n])

            cursor += len(enc.ids)
            pos += len(enc.ids)
            offsets[w, b + 1] = cursor
            if b + 1 == count:
                # Reduce the whole window in the same order as the original
                # implementation. A mean of block means would weight short blocks incorrectly.
                for name, parts in features.items():
                    x = parts[0] if count == 1 else np.concatenate(parts, axis=0)
                    writer.append(f"window_{name}_mean.npy", x.mean(axis=0, keepdims=True))
                writer.append("window_side_summary", side.reshape(1, -1))
                writer.append("token_masks", np.asarray(tokens, dtype=bool)[None])
                writer.append_masks(np.asarray(obs, dtype=bool)[None], n_windows)
                if scales:
                    if w == 0:
                        plan.arrays["side_units"] = np.asarray(units, dtype=str)
                    writer.append("window_row_valid", valid_rows[None])
                    writer.append("physical_scale", np.asarray(scales, dtype=np.float64)[None])
                    writer.append("physical_offset", np.asarray(shifts, dtype=np.float64)[None])

    if offsets is None:
        raise ValueError("No valid observation windows produced from input.")
    window_offsets = np.append(offsets[:, 0], cursor)
    counts = np.diff(window_offsets)
    metadata = {
        **plan.arrays,
        "window_times_s": plan.times,
        "window_token_offsets": window_offsets,
        "block_token_offsets": offsets,
        "grid_shape": np.asarray(grid, dtype=np.int64),
    }
    manifest = {
        "bundle_type": "brainmu_neural_bundle_v1",
        "entry": key,
        "route": tok.species,
        "asset_sha256": tok.sha256,
        "weight_state": tok.weight_state,
        "training_step": getattr(tok, "step", None),
        "tokenizer_version": bt.__version__,
        "device_used": str(tok.device),
        "n_windows": n_windows,
        "blocks_per_window": n_blocks,
        "total_tokens": cursor,
        "tokens_per_window_min_mean_max": [int(counts.min()), round(float(counts.mean()), 1), int(counts.max())],
        "grid_shape": list(grid),
        "patch_shape": list(entry.patch),
        "selected_rate_hz": rate,
        "token_step_s": round(step, 6),
        "time_span_s": [float(plan.times[:, 0].min()), float(plan.times[:, 1].max())],
        "row_labels": plan.rows,
        "n_rows": len(plan.rows),
        "representations_saved": sorted(reps),
        **plan.extra,
    }
    return metadata, manifest


def encode_neural_to_bundle(
    npz_path: str | Path,
    entry_key: str,
    output_dir: str | Path,
    *,
    representations: list[str] | None = None,
    window_s: float | None = None,
    stride_s: float | None = None,
    rate_hz: float | None = None,
    route_override: str | None = None,
    batch_strict_repro: bool = False,
    runtime: ModelRuntime | None = None,
) -> dict[str, Any]:
    """Encode canonical neural/behavior .npz into a new or empty NeuralBundle directory."""
    for name, value in (("window_s", window_s), ("stride_s", stride_s), ("rate_hz", rate_hz)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            return {"status": "error", "stage": "validation", "errors": [f"{name} must be finite and positive."]}
    if "/fmri_" in entry_key and (window_s is not None or stride_s is not None):
        return {"status": "error", "stage": "validation", "errors": [
            "Omit window_s and stride_s for fMRI. Use frame_pairs for dynamic fMRI. Static maps cover the run."
        ]}
    reps = set(representations or ["ids", "prequant", "side_info"])
    reps.update({"ids", "side_info", "codevec"})
    invalid = reps - {"ids", "side_info", "codevec", "prequant", "encoder_features", "decoder_features"}
    if invalid:
        return {"status": "error", "stage": "validation", "errors": [
            f"Unknown representations {sorted(invalid)}. Use ids, prequant, codevec, encoder_features or decoder_features."
        ]}

    src_p = Path(npz_path).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    if not src_p.is_file():
        return {"status": "error", "stage": "validation", "errors": [f"File not found: {src_p}"]}
    if out_p.exists() and (not out_p.is_dir() or any(out_p.iterdir())):
        return {"status": "error", "stage": "validation", "errors": ["Choose a new or empty output_dir for each NeuralBundle."]}

    t0 = time.time()
    with open_npz(src_p) as source:
        volumes = []
        val = validate_prepared_npz(src_p, entry_key, rate_hz=rate_hz, _source=source, _volumes=volumes)
        if val["status"] == "error":
            return {"status": "error", "stage": "validation", "errors": val["errors"], "warnings": val.get("warnings", [])}
        hz = val["summary"].get("dry_run", {}).get("effective_rate_hz")
        if hz is not None:
            for name, seconds in (("window_s", window_s), ("stride_s", stride_s)):
                if seconds is not None and seconds * hz < 1.0 - 1e-9:
                    return {"status": "error", "stage": "validation", "errors": [f"{name} is shorter than one sample at {hz} Hz."]}

        rt = runtime or get_runtime()
        with BundleWriter.create(out_p) as writer:
            with rt.lock:
                tok = rt.get_tokenizer(entry_key, route_override=route_override)
                plan = plan_windows(tok, source, entry_key, window_s, stride_s, rate_hz, volumes[0] if volumes else None)
                metadata, manifest = _encode_batches(tok, entry_key, plan, writer, reps, batch_strict_repro)
            if "run_sha256" in manifest:
                manifest["clock_source"] = "tr_s"
            else:
                manifest["source_sha256"] = _signal_sha256(source)
                manifest.setdefault("clock_source", "timestamps_s" if "timestamps_s" in source else "sampling_rate")
                val["warnings"].extend(plan.grid_warnings(window_s, stride_s, val["summary"].get("training_minimum_window_s")))
            if "trial_id" in source:
                metadata["window_trial_id"] = source["trial_id"].astype(str)
            manifest.update(source_npz=str(src_p), window_s=window_s, stride_s=stride_s)
            if val["warnings"]:
                manifest["warnings"] = val["warnings"]
            writer.finish(metadata, manifest, t0)

    return {
        "status": "ok",
        "bundle_dir": str(out_p),
        "manifest": manifest,
        "warnings": val["warnings"],
    }


def _band_error_ratio(target: np.ndarray, recon: np.ndarray, mask: np.ndarray, fs: float, t_len: int) -> dict[str, float]:
    """Pool error and signal power on complete, normalized traces across all sensor slots."""
    if t_len < 32 or fs <= 0:
        return {}
    valid_rows = mask[..., :t_len].all(axis=-1)
    if not valid_rows.any():
        return {}
    x = target[valid_rows, :t_len].astype(np.float64)
    y = recon[valid_rows, :t_len].astype(np.float64)
    err = y - x
    freqs = np.fft.rfftfreq(t_len, d=1.0 / fs)
    xf = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    ef = np.abs(np.fft.rfft(err, axis=-1)) ** 2
    nyq = fs / 2.0
    out: dict[str, float] = {}
    for label, f_lo, f_hi in EEG_PHYSIOLOGICAL_BANDS:
        hi = min(f_hi, nyq)
        if hi <= f_lo + 0.5:
            continue
        sel = (freqs >= f_lo) & (freqs < hi)
        denom = float(xf[:, sel].sum())
        if denom > 1e-20:
            out[f"{label} ({f_lo}-{f_hi}Hz)"] = round(float(ef[:, sel].sum() / denom), 4)
    for label, f_lo, f_hi in (("Physiological_0.5_45Hz", 0.5, min(45.0, nyq)),):
        if f_hi <= f_lo + 1.0:
            continue
        sel = (freqs >= f_lo) & (freqs < f_hi)
        denom = float(xf[:, sel].sum())
        if denom > 1e-20:
            out[label] = round(float(ef[:, sel].sum() / denom), 4)
    return out


def _fmri_multiscale_metrics(target: np.ndarray, recon: np.ndarray, mask: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute 1x, 2x2x2, and 4x4x4 spatial block NMSE and Pearson r inside brain mask."""
    results: dict[str, dict[str, float]] = {}
    for scale in (1, 2, 4):
        if scale == 1:
            t_v = target[mask].astype(np.float64)
            r_v = recon[mask].astype(np.float64)
        else:
            # target shape: [C, F, X, Y, Z], X=Y=Z=96 divisible by 2 and 4
            c, f, x, y, z = target.shape
            m_blk = mask.reshape(c, f, x // scale, scale, y // scale, scale, z // scale, scale)
            cnt = m_blk.sum(axis=(3, 5, 7))
            valid_blk = cnt > 0
            t_sum = np.where(mask, target, 0.0).reshape(c, f, x // scale, scale, y // scale, scale, z // scale, scale).sum(axis=(3, 5, 7))
            r_sum = np.where(mask, recon, 0.0).reshape(c, f, x // scale, scale, y // scale, scale, z // scale, scale).sum(axis=(3, 5, 7))
            t_v = (t_sum[valid_blk] / cnt[valid_blk]).astype(np.float64)
            r_v = (r_sum[valid_blk] / cnt[valid_blk]).astype(np.float64)
        var = float(np.sum((t_v - t_v.mean()) ** 2))
        sse = float(np.sum((r_v - t_v) ** 2))
        nmse = sse / max(var, 1e-20)
        corr = float(np.corrcoef(t_v, r_v)[0, 1]) if t_v.size > 2 else 0.0
        results[f"{scale}x{scale}x{scale}"] = {"nmse": round(nmse, 4), "pearson": round(corr, 4)}
    return results


def decode_and_qc_bundle(
    bundle_dir: str | Path,
    raw_npz_path: str | Path | None = None,
    max_eval_windows: int = 8,
    save_reconstructed_physical: bool = False,
    route_override: str | None = None,
    runtime: ModelRuntime | None = None,
) -> dict[str, Any]:
    """Decode tokens from a NeuralBundle, restore physical units, compute QC metrics, and plot diagnostics."""
    rt = runtime or get_runtime()
    bdir = Path(bundle_dir).expanduser().resolve()
    manifest = read_manifest(bdir)
    if manifest.get("bundle_type") == "brainrosetta_tokens_v1":
        raise ValueError("QC requires a native bundle and reference signal. For v1 fMRI use reconstruct_fmri.")
    entry_key = manifest["entry"]
    src_npz = Path(raw_npz_path).expanduser().resolve() if raw_npz_path else bdir / manifest["source_npz"]
    if raw_npz_path and not src_npz.is_file():
        raise FileNotFoundError(f"QC reference not found: {src_npz}")

    with open_npz(bundle_file(bdir, manifest, "tokens_and_side.npz")) as tz:
        ids_flat = tz["ids_flat"]
        block_offsets = tz["block_token_offsets"]
        token_masks = tz["token_masks"]
        obs_masks = tz["obs_masks"]
        grid_shape = tuple(int(x) for x in tz["grid_shape"])
        phys_scale = tz["physical_scale"] if "physical_scale" in tz else None
        phys_offset = tz["physical_offset"] if "physical_offset" in tz else None
        window_times_s = tz["window_times_s"]
        n_windows, n_blocks = token_masks.shape[:2]
        eval_indices = np.linspace(0, n_windows - 1, min(n_windows, max(1, max_eval_windows)), dtype=int).tolist()
        export_metadata = {}
        if save_reconstructed_physical:
            for key in ("channel_names", "channel_rows", "channel_slots", "channel_groups",
                        "channel_regions", "channel_xyz", "side_units"):
                if key in tz:
                    export_metadata[key] = tz[key]
            for key in ("window_trial_id", "window_partial", "window_source_times_s"):
                if key in tz:
                    export_metadata[key] = tz[key][eval_indices]
    warnings = []
    if len(eval_indices) < n_windows:
        warnings.append(f"Only {len(eval_indices)} of {n_windows} windows decoded. Missing intervals cannot be used "
                        f"as reconstructed data. Set max_eval_windows={n_windows} for full coverage.")
    if save_reconstructed_physical and (phys_scale is None or phys_offset is None):
        warnings.append("No physical reconstruction exported. The bundle lacks physical scale or offset.")

    with rt.lock:
        tok = rt.get_tokenizer(entry_key, route_override=route_override)
        check_tokenizer(manifest, tok.sha256)
        entry_obj = tok.entry(entry_key)
        raw_windows_blocks = None
        identity = "unavailable"
        if src_npz.is_file():
            with open_npz(src_npz) as source:
                identity = "unverified"
                if "source_sha256" in manifest:
                    if manifest["source_sha256"] != _signal_sha256(source):
                        raise ValueError("QC source_sha256 differs from the encoded recording. Supply the original input.")
                    identity = "verified"
                plan = plan_windows(
                    tok, source, entry_key, manifest.get("window_s"), manifest.get("stride_s"),
                    float(manifest["selected_rate_hz"]) if entry_obj.layout == "grid_2d" and entry_key != "behavior/continuous" else None,
                )
                if entry_obj.layout == "volume_4d" and "run_sha256" in manifest:
                    for field in ("run_sha256", "run_shape", "fmri_normalization", "affine", "space"):
                        if plan.extra.get(field) != manifest.get(field):
                            raise ValueError(f"QC source {field} differs from the encoded fMRI data.")
                    identity = "verified"
                if identity == "unverified":
                    warnings.append("Legacy bundle has no recording fingerprint. Check reference identity before using QC scores.")
                if plan.times.shape != window_times_s.shape or not np.allclose(plan.times, window_times_s, atol=1e-6, rtol=0):
                    raise ValueError("QC source window times differ from the bundle. Check the input clock or re-encode with the current window boundaries.")
                raw_windows_blocks = {i: plan.prepare(i) for i in eval_indices}
                del plan

        decoded_by_win: dict[int, list[np.ndarray]] = {}
        phys_recon_by_win: dict[int, np.ndarray] = {}
        for w in eval_indices:
            enc_blocks: list[bt.Encoded] = []
            masks_w: list[np.ndarray] = []
            for b in range(n_blocks):
                a, b_end = int(block_offsets[w, b]), int(block_offsets[w, b + 1])
                enc_blocks.append(
                    tok.from_ids(
                        entry_key, ids_flat[a:b_end].copy(), token_masks[w, b].copy(),
                        checkpoint_sha256=tok.sha256,
                    )
                )
                # Large archive members are mapped read-only. Torch expects
                # writable buffers, so copy only the blocks selected for QC.
                masks_w.append(obs_masks[w, b].copy())
            rec_norm_list = tok.decode(enc_blocks, masks=masks_w)
            decoded_by_win[w] = rec_norm_list

            if save_reconstructed_physical and phys_scale is not None and phys_offset is not None:
                # Stitch row blocks back to [Slots, TotalCanvasRows, T]
                phys_blocks = []
                for b, r_norm in enumerate(rec_norm_list):
                    p_blk = np.where(
                        obs_masks[w, b],
                        r_norm.astype(np.float64) * phys_scale[w, b] + phys_offset[w, b],
                        np.nan,
                    )
                    phys_blocks.append(p_blk.astype(np.float32))
                stitched = np.concatenate(phys_blocks, axis=1)
                n_rows = max(1, int(manifest.get("n_rows", stitched.shape[1])))
                phys_recon_by_win[w] = stitched[:, :n_rows, :]

    # Codebook health across ALL tokens in the bundle
    perplexities = []
    unique_codes = []
    for cb in range(bt.N_CODEBOOKS):
        counts = np.bincount(ids_flat[:, cb], minlength=bt.CODEBOOK_SIZE).astype(np.float64)
        probs = counts[counts > 0] / max(1.0, float(counts.sum()))
        entropy = -float(np.sum(probs * np.log(probs)))
        perplexities.append(round(math.exp(entropy), 1))
        unique_codes.append(int((counts > 0).sum()))

    qc_metrics: dict[str, Any] = {
        "evaluated_windows": eval_indices,
        "reference_identity": identity,
        "codebook_health": {
            "unique_codes_per_book": unique_codes,
            "perplexity_per_book": perplexities,
            "mean_perplexity": round(float(np.mean(perplexities)), 1),
        },
    }

    # Compare against ground-truth canvas when source .npz is available and window count matches
    fig_path = bdir / "qc_overview.png"
    references = {}
    if raw_windows_blocks is not None:
        sse_total = 0.0
        tgt_vals_all: list[np.ndarray] = []
        rec_vals_all: list[np.ndarray] = []
        band_acc: dict[str, list[float]] = {}
        fmri_scales_acc: dict[str, list[tuple[float, float]]] = {}
        phys_ch_corrs: list[float] = []

        for w in eval_indices:
            if w in phys_recon_by_win:
                references[f"reference_{w}"] = np.full_like(phys_recon_by_win[w], np.nan)
            for b in range(n_blocks):
                prep = raw_windows_blocks[w][b]
                rec_n = decoded_by_win[w][b]
                m = prep.mask
                tv = prep.input[m].astype(np.float64)
                rv = rec_n[m].astype(np.float64)
                sse_total += float(np.sum((rv - tv) ** 2))
                tgt_vals_all.append(tv)
                rec_vals_all.append(rv)

                if entry_obj.layout == "volume_4d":
                    f_m = _fmri_multiscale_metrics(prep.input, rec_n, m)
                    for sk, sv in f_m.items():
                        fmri_scales_acc.setdefault(sk, []).append((sv["nmse"], sv["pearson"]))
                elif entry_key in ("human/eeg", "human/ieeg", "human/meg", "monkey/eeg", "monkey/ieeg", "mouse/eeg"):
                    br = _band_error_ratio(prep.input, rec_n, m, float(prep.rate_hz), prep.n_time)
                    for bk, bv in br.items():
                        band_acc.setdefault(bk, []).append(bv)

                if prep.physical_scale is not None:
                    p_gt = prep.to_physical(prep.input)
                    p_rc = prep.to_physical(rec_n)
                    if w in phys_recon_by_win:
                        rows = slice(prep.row_offset, prep.row_offset + len(prep.rows))
                        references[f"reference_{w}"][:, rows] = np.where(m[:, :len(prep.rows)], p_gt[:, :len(prep.rows)], np.nan)
                    # A channel is a (slot, row) pair. Each observed trace contributes once per window.
                    for slot, row in np.argwhere(m.sum(axis=-1) > 8):
                        observed = m[slot, row]
                        x, y = p_gt[slot, row, observed], p_rc[slot, row, observed]
                        if np.ptp(x) > 0 and np.ptp(y) > 0:
                            phys_ch_corrs.append(float(np.corrcoef(x, y)[0, 1]))

        all_tv = np.concatenate(tgt_vals_all)
        all_rv = np.concatenate(rec_vals_all)
        target_var = float(np.sum((all_tv - all_tv.mean()) ** 2))
        norm_nmse = sse_total / max(target_var, 1e-20)
        norm_pearson = float(np.corrcoef(all_tv, all_rv)[0, 1]) if all_tv.size > 2 else 0.0

        qc_metrics["normalized_domain"] = {
            "nmse": round(norm_nmse, 5),
            "pearson_r": round(norm_pearson, 5),
        }
        if phys_ch_corrs:
            qc_metrics["physical_domain"] = {
                "n_channel_windows": len(phys_ch_corrs),
                "median_channel_pearson_r": round(float(np.median(phys_ch_corrs)), 5),
                "p10_channel_pearson_r": round(float(np.percentile(phys_ch_corrs, 10)), 5),
            }
        if band_acc:
            qc_metrics["spectral_scope"] = "Complete normalized traces across all slots, averaged over blocks and windows."
            qc_metrics["spectral_band_error_over_input"] = {
                k: round(float(np.mean(v)), 4) for k, v in band_acc.items()
            }
        if fmri_scales_acc:
            qc_metrics["fmri_multiscale_spatial_blocks"] = {
                k: {
                    "nmse": round(float(np.mean([x[0] for x in v])), 4),
                    "pearson_r": round(float(np.mean([x[1] for x in v])), 4),
                }
                for k, v in fmri_scales_acc.items()
            }

        plot_w = eval_indices[len(eval_indices) // 2]
        _render_qc_figure(
            fig_path,
            entry_key=entry_key,
            prep=raw_windows_blocks[plot_w][0],
            rec_norm=decoded_by_win[plot_w][0],
            token_mask=token_masks[plot_w, 0],
            grid_shape=grid_shape,
            qc_metrics=qc_metrics,
            win_time=window_times_s[plot_w],
        )
    else:
        _render_decode_only_figure(
            fig_path,
            entry_key=entry_key,
            rec_norm=decoded_by_win[eval_indices[0]][0],
            token_mask=token_masks[eval_indices[0], 0],
            grid_shape=grid_shape,
            perplexities=perplexities,
        )

    saved_recon_path = None
    if save_reconstructed_physical and phys_recon_by_win:
        saved_recon_path = str(bdir / "reconstructed_physical_eval.npz")
        for key in ("row_labels", "space", "xyz_unit", "clock_source", "source_sha256"):
            if key in manifest:
                export_metadata[key] = manifest[key]
        np.savez_compressed(
            saved_recon_path,
            evaluated_windows=np.asarray(eval_indices, dtype=np.int64),
            total_windows=n_windows,
            window_times_s=window_times_s[eval_indices],
            fs=manifest["selected_rate_hz"],
            **export_metadata,
            **references,
            **{f"window_{w}": phys_recon_by_win[w] for w in eval_indices},
        )

    (bdir / "qc_report.json").write_text(json.dumps(qc_metrics, indent=2) + "\n", encoding="utf-8")
    nd_m = qc_metrics.get("normalized_domain", {})
    pd_m = qc_metrics.get("physical_domain", {})
    if not nd_m:
        explanation = {
            "what_and_why": "Decoded tokens and checked codebook usage.",
            "how_computed": "The original recording was unavailable for a reconstruction comparison.",
            "key_finding": "Signal fidelity was not measured.",
        }
    elif entry_obj.layout == "volume_4d":
        domain = "standardized BOLD frames" if entry_obj.representation == "dynamic" else "mean and log-scale maps"
        explanation = {
            "what_and_why": f"Compared reconstructed {domain} inside the run's brain mask.",
            "how_computed": "Normalization uses the whole run. Spatial scores average the evaluated windows at each block size.",
            "key_finding": f"Normalized voxel correlation r = {nd_m['pearson_r']}, NMSE = {nd_m['nmse']}.",
        }
    else:
        explanation = {
            "what_and_why": "Measured reconstruction fidelity on the selected windows.",
            "how_computed": "Compared valid normalized samples. Physical correlations use nonconstant channels "
                            "with at least nine paired samples per window across all slots.",
            "key_finding": f"Overall r = {nd_m['pearson_r']}, median per-channel physical r = {pd_m.get('median_channel_pearson_r', 'N/A')}.",
        }
    return {
        "status": "ok",
        "entry": entry_key,
        "bundle_dir": str(bdir),
        "total_windows": n_windows,
        "all_windows_decoded": len(eval_indices) == n_windows,
        "warnings": warnings,
        "scientific_explanation": explanation,
        "qc_metrics": qc_metrics,
        "report_path": str(bdir / "qc_report.json"),
        "qc_figure_path": str(fig_path),
        "reconstructed_physical_npz": saved_recon_path,
    }


def _render_qc_figure(
    fig_path: Path,
    *,
    entry_key: str,
    prep: pp.Prepared,
    rec_norm: np.ndarray,
    token_mask: np.ndarray,
    grid_shape: tuple[int, ...],
    qc_metrics: dict[str, Any],
    win_time: np.ndarray,
) -> None:
    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)
    nd = qc_metrics.get("normalized_domain", {})
    title_str = (
        f"Stage 3 · brainµ Tokenization Fidelity ({entry_key}, Window {win_time[0]:.1f}–{win_time[1]:.1f} s | "
        f"Waveform r = {nd.get('pearson_r', 0):.4f}, Relative Error = {nd.get('nmse', 0)*100:.2f}%)"
    )
    fig.suptitle(title_str, fontsize=11, fontweight="bold")

    if len(grid_shape) == 4:  # fMRI volume slice
        mid_z = prep.input.shape[-1] // 2
        axes[0].imshow(prep.input[0, 0, :, :, mid_z].T, origin="lower", cmap="coolwarm")
        axes[0].set_title("Target Standardized Slice (mid-Z)")
        axes[1].imshow(rec_norm[0, 0, :, :, mid_z].T, origin="lower", cmap="coolwarm")
        axes[1].set_title("Decoded Slice (mid-Z)")
        scales = qc_metrics.get("fmri_multiscale_spatial_blocks", {})
        labels = list(scales.keys())
        corrs = [scales[k]["pearson_r"] for k in labels]
        axes[2].bar(labels, corrs, color="#2b6cb0")
        axes[2].set_ylim(0, 1.05)
        axes[2].set_title("Multi-scale Block Pearson r")
    else:
        has_p = prep.physical_scale is not None
        gt = prep.to_physical(prep.input) if has_p else prep.input
        rc = prep.to_physical(rec_norm) if has_p else rec_norm
        # The preview uses one slot to keep its physical units consistent (e.g. T vs T/m).
        slot, first = np.argwhere(prep.mask.any(axis=-1))[0]
        unit_lbl = prep.physical_units[slot][first] if prep.physical_units else "norm"
        disp_scale = 1e6 if unit_lbl == "V" else 1.0
        disp_unit = "uV" if unit_lbl == "V" else unit_lbl
        n_t = int(prep.n_time)
        fs = float(prep.rate_hz)
        t_ax = np.arange(n_t) / max(fs, 1e-6)
        valid_row_indices = [ri for ri in range(len(prep.rows)) if prep.mask[slot, ri, :n_t].any()]
        show_rows = valid_row_indices[: min(4, len(valid_row_indices))]
        offset_step = 0.0
        valid_stds = [float(np.std(gt[slot, i, :n_t] * disp_scale)) for i in show_rows]
        if valid_stds:
            offset_step = 3.5 * float(np.median(valid_stds)) or 1.0
        for k_plot, i in enumerate(show_rows):
            y_off = k_plot * offset_step
            gt_tr = gt[slot, i, :n_t] * disp_scale
            rc_tr = rc[slot, i, :n_t] * disp_scale
            dc_i = float(np.mean(gt_tr))
            axes[0].plot(t_ax, (gt_tr - dc_i) + y_off, color=PALETTE["navy"], lw=1.15, alpha=0.9, label="Clean Input" if k_plot == 0 else None)
            axes[0].plot(t_ax, (rc_tr - dc_i) + y_off, color=PALETTE["vermilion"], lw=1.05, alpha=0.9, ls="--", label="brainµ Decoded" if k_plot == 0 else None)
        if show_rows:
            axes[0].set_yticks([k * offset_step for k in range(len(show_rows))])
            axes[0].set_yticklabels([f"{prep.rows[i]}" for i in show_rows])
        axes[0].set_xlabel("Seconds in window")
        axes[0].set_ylabel(f"Channels ({disp_unit}, mean-centered)")
        axes[0].set_title(f"A. Physical Waveforms (slot {slot})")
        axes[0].legend(loc="upper right", fontsize=8)
        despine(axes[0])

        if n_t >= 32 and fs >= 4.0 and show_rows:
            nper = min(256, n_t)
            f_q, p_gt = sp_signal.welch(gt[slot, show_rows, :n_t] * disp_scale, fs=fs, nperseg=nper, axis=-1)
            _, p_rc = sp_signal.welch(rc[slot, show_rows, :n_t] * disp_scale, fs=fs, nperseg=nper, axis=-1)
            f_cap = 45.0 if entry_key.endswith("eeg") else min(120.0, 0.48 * fs)
            f_mask = (f_q >= 0.5) & (f_q <= min(f_cap, float(f_q[-1])))
            axes[1].plot(f_q[f_mask], 10.0 * np.log10(np.mean(p_gt[:, f_mask], axis=0) + 1e-20), color=PALETTE["navy"], lw=1.5, label="Clean Input PSD")
            axes[1].plot(f_q[f_mask], 10.0 * np.log10(np.mean(p_rc[:, f_mask], axis=0) + 1e-20), color=PALETTE["vermilion"], lw=1.35, ls="--", label="brainµ Decoded PSD")
            axes[1].set_xlabel(f"Physiological Frequency Range (0.5–{min(f_cap, float(f_q[-1])):.0f} Hz)")
            axes[1].set_ylabel(f"PSD (dB re: 1 {disp_unit}²/Hz)")
            axes[1].set_title("B. Physiological Spectrum Preservation")
            axes[1].legend(fontsize=8)
        else:
            axes[1].plot(gt[slot, first, :n_t], rc[slot, first, :n_t], ".", alpha=0.5, color="#2b6cb0")
            axes[1].set_title("B. Sample-wise Input vs Decoded")
        despine(axes[1])

        band_errs = qc_metrics.get("spectral_band_error_over_input", {})
        band_items = [(k.split(" ")[0], 100.0 * max(0.0, 1.0 - v)) for k, v in band_errs.items() if k != "Physiological_0.5_45Hz"]
        if band_items:
            b_names = [x[0] for x in band_items]
            b_fid = [x[1] for x in band_items]
            axes[2].bar(b_names, b_fid, color=PALETTE["teal"], width=0.6, alpha=0.9)
            axes[2].set_ylim(max(0.0, min(b_fid) - 10.0), 102.0)
            axes[2].set_ylabel("Explained Spectral Energy (%)")
            axes[2].set_title("C. Fidelity by Physiological Band")
            axes[2].tick_params(axis="x", rotation=18)
        else:
            g2d = token_mask.reshape(grid_shape)
            axes[2].imshow(g2d, aspect="auto", interpolation="nearest", cmap="Blues")
            axes[2].set_title(f"C. Active Token Grid {grid_shape}")
        despine(axes[2])

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_path)
    plt.close(fig)


def _render_decode_only_figure(
    fig_path: Path,
    *,
    entry_key: str,
    rec_norm: np.ndarray,
    token_mask: np.ndarray,
    grid_shape: tuple[int, ...],
    perplexities: list[float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    axes[0].bar([f"CB{i}" for i in range(len(perplexities))], perplexities, color="#3182ce")
    axes[0].set_title(f"{entry_key} Codebook Perplexity")
    if len(grid_shape) == 2:
        axes[1].imshow(token_mask.reshape(grid_shape), aspect="auto", cmap="Blues")
        axes[1].set_title(f"Active Token Grid {grid_shape}")
    else:
        axes[1].plot(rec_norm.reshape(-1)[:500])
        axes[1].set_title("Decoded Normalized Sample")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def summarize_neural_bundle(bundle_dir: str | Path, top_k: int = 5) -> dict[str, Any]:
    """Summarize channel quality, temporal neural state transitions, and representation geometry for Agent inspection."""
    bdir = Path(bundle_dir).expanduser().resolve()
    manifest = read_manifest(bdir)
    if manifest.get("bundle_type") == "brainrosetta_tokens_v1":
        raise ValueError("This summary needs native signal masks. Use inspect_neural_bundle for imported tokens.")
    win_preq = np.load(bundle_file(bdir, manifest, "window_prequant_mean.npy"))
    with np.load(bundle_file(bdir, manifest, "tokens_and_side.npz"), allow_pickle=False) as tz:
        window_times_s = tz["window_times_s"]
        win_offsets = tz["window_token_offsets"]
        phys_scale = tz["physical_scale"] if "physical_scale" in tz else None
        obs_masks = tz["obs_masks"]

    n_windows = len(window_times_s)
    row_labels = manifest.get("row_labels") or []
    n_rows = len(row_labels)

    # 1. Channel/row amplitude & observation diagnostics
    channel_diagnostics: dict[str, Any] = {}
    ch_scales_matrix = None
    if phys_scale is not None and n_rows > 0:
        # Stitch block scales [W, B, Slots, CanvasRows, 1] -> [W, ActiveRows]
        stitched_s = np.concatenate([phys_scale[:, b, 0, :, 0] for b in range(phys_scale.shape[1])], axis=1)[:, :n_rows]
        stitched_obs = np.concatenate(
            [obs_masks[:, b, 0, :, :].mean(axis=-1) for b in range(obs_masks.shape[1])], axis=1
        )[:, :n_rows]
        ch_scales_matrix = stitched_s
        med_per_ch = np.median(stitched_s, axis=0)
        obs_per_ch = np.mean(stitched_obs, axis=0)
        global_med = float(np.median(med_per_ch[med_per_ch > 0])) if (med_per_ch > 0).any() else 1.0

        high_var_idx = np.argsort(med_per_ch)[::-1][: min(top_k, n_rows)]
        low_obs_idx = [i for i in range(n_rows) if obs_per_ch[i] < 0.8]
        outlier_high = [
            {"channel": row_labels[i], "median_scale": float(f"{med_per_ch[i]:.4e}"), "ratio_to_median": round(float(med_per_ch[i] / global_med), 2)}
            for i in high_var_idx
            if med_per_ch[i] > 2.5 * global_med
        ]
        channel_diagnostics = {
            "n_channels": n_rows,
            "global_median_scale": float(f"{global_med:.4e}"),
            "high_amplitude_outlier_channels": outlier_high,
            "low_coverage_channels": [{"channel": row_labels[i], "valid_fraction": round(float(obs_per_ch[i]), 3)} for i in low_obs_idx[:top_k]],
        }

    # 2. Temporal neural state transitions in prequant space
    norms = np.linalg.norm(win_preq, axis=-1, keepdims=True) + 1e-12
    unit_preq = win_preq / norms
    sim_matrix = unit_preq @ unit_preq.T
    step_shifts = []
    for w in range(1, n_windows):
        cos_dist = float(1.0 - np.sum(unit_preq[w] * unit_preq[w - 1]))
        step_shifts.append((cos_dist, w))
    step_shifts_sorted = sorted(step_shifts, reverse=True)[: min(top_k, len(step_shifts))]
    transitions = [
        {
            "boundary_window_idx": w,
            "timestamp_s": round(float(window_times_s[w, 0]), 3),
            "cosine_shift": round(dist, 5),
        }
        for dist, w in step_shifts_sorted
    ]

    # PCA spectrum of window neural trajectory
    pca_explained: list[float] = []
    if n_windows >= 3:
        centered = win_preq - win_preq.mean(axis=0, keepdims=True)
        _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
        var_e = (s_vals**2) / max(float(np.sum(s_vals**2)), 1e-20)
        pca_explained = [round(float(v), 4) for v in var_e[: min(5, len(var_e))]]

    fig_path = bdir / "neural_summary.png"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=140)
    fig.suptitle(f"brainµ Neural Summary: {manifest['entry']} ({n_windows} windows, {manifest['time_span_s'][0]}..{manifest['time_span_s'][1]} s)", fontsize=11, fontweight="bold")
    if ch_scales_matrix is not None and n_rows > 1:
        im0 = axes[0].imshow(np.log10(np.maximum(ch_scales_matrix.T, 1e-12)), aspect="auto", cmap="magma")
        axes[0].set_xlabel("Window index")
        axes[0].set_ylabel("Channel index")
        axes[0].set_title("Log10 Channel Scale Across Windows")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)
    else:
        axes[0].plot(window_times_s[:, 0], np.diff(win_offsets), marker="o", color="#2b6cb0")
        axes[0].set_xlabel("Window start (s)")
        axes[0].set_title("Active Tokens per Window")

    im1 = axes[1].imshow(sim_matrix, vmin=-0.2, vmax=1.0, cmap="viridis", aspect="auto")
    axes[1].set_xlabel("Window index")
    axes[1].set_ylabel("Window index")
    axes[1].set_title("Window-by-Window Cosine Similarity")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    if step_shifts:
        t_mids = [float(window_times_s[w, 0]) for _, w in sorted(step_shifts, key=lambda x: x[1])]
        d_vals = [d for d, _ in sorted(step_shifts, key=lambda x: x[1])]
        axes[2].plot(t_mids, d_vals, marker="o", color="#dd6b20", lw=1.4)
        axes[2].set_xlabel("Boundary timestamp (s)")
        axes[2].set_ylabel("1 - Cosine Similarity")
        axes[2].set_title("Temporal Neural State-Transition Curve")
    else:
        axes[2].bar(range(min(16, win_preq.shape[1])), win_preq[0, :16], color="#3182ce")
        axes[2].set_title("Single-Window Prequant Profile (first 16d)")

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    summary_out = {
        "status": "ok",
        "bundle_dir": str(bdir),
        "entry": manifest["entry"],
        "n_windows": n_windows,
        "time_span_s": manifest["time_span_s"],
        "channel_diagnostics": channel_diagnostics,
        "temporal_dynamics": {
            "top_state_transitions": transitions,
            "top_pca_variance_explained": pca_explained,
            "mean_inter_window_cosine_similarity": (
                round(float(sim_matrix.sum(dtype=np.float64) - sim_matrix.trace(dtype=np.float64))
                      / (n_windows * (n_windows - 1)), 4) if n_windows > 1 else None
            ),
        },
        "summary_figure_path": str(fig_path),
    }
    summary_out["report_path"] = str(bdir / "neural_summary.json")
    (bdir / "neural_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    return summary_out
