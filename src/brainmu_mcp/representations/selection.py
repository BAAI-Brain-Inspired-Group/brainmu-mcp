"""Index existing tokens without model access or window-level averaging."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..array_io import open_npz
from .alignment import (
    filter_ids,
    fit_clock,
    intervals,
    left_edge,
    read_trials,
    save_result,
)
from .bundle import bundle_file, read_manifest, resampling_bounds, window_side_summary
from .spatial import sensor_matches, volume_overlap


def _pair(bounds, name):
    return intervals([bounds], name)[0]


def _time_rows(times, ok, bounds, mode):
    """Visit candidate intervals using sorted starts. Tokens may be in block or trial order."""
    indices = np.flatnonzero(ok)
    start, end = times[indices].T
    if mode == "center":
        start = end = start + (end - start) * 0.5
    order = np.argsort(start, kind="stable")
    start, end, indices = start[order], end[order], indices[order]
    latest = np.maximum.accumulate(end)
    for lo, hi in bounds:
        if hi <= lo:
            yield indices[:0]
            continue
        right = start.searchsorted(left_edge(hi))
        if mode == "overlap":
            lo = -left_edge(-lo)
            left = latest.searchsorted(lo, side="right")
            hit = indices[left:right][end[left:right] > lo]
        else:
            left = start.searchsorted(left_edge(lo))
            hit = indices[left:right]
            if mode == "contained":
                hit = hit[end[left:right] <= -left_edge(-hi)]
        yield np.sort(hit)


def _epoch_matches(labels, bounds, window_ids, offsets, times, ok, mode):
    # Repeated relative clocks are common. Visit each window only for its own trial.
    by_id = {}
    for label, row in zip(window_ids, offsets):
        by_id.setdefault(label, []).append(slice(row[0], row[-1]))
    for label, span in zip(labels, bounds):
        hits = []
        for part in by_id.get(label, []):
            local = ok[part]
            rows = np.flatnonzero(local) if span is None else next(_time_rows(times[part], local, [span], mode))
            hits.append(rows + part.start)
        yield np.concatenate(hits) if hits else np.empty(0, dtype=np.int64)


def _select_side(z, manifest, data, channels, regions):
    """Keep each source window once, even when several tokens or trials share it."""
    side = window_side_summary(z, manifest)
    if "row_labels" not in manifest:
        raise ValueError("Exporting side_info requires row_labels in manifest.json.")
    labels = manifest["row_labels"]
    times = intervals(z.get("window_times_s"))
    if len(times) != len(side):
        raise ValueError("window_times_s and window_side_summary must describe the same windows.")
    source = np.unique(data["window_indices"])
    selected = side.reshape(len(side), 2, -1, len(labels))[source]
    if "side_units" in z:
        data["side_units"] = z["side_units"]
    if "window_row_valid" in z:
        data["window_row_valid"] = z["window_row_valid"][source]
    if channels is not None or regions is not None:
        # A matching token can contain other rows or several slots at the same position.
        keep = np.ones(len(z["channel_rows"]), bool)
        if channels is not None:
            keep &= np.isin(z["channel_names"], channels)
        if regions is not None:
            keep &= np.isin(z["channel_regions"], regions)
        mask = np.zeros(selected.shape[2:], bool)
        slots, rows = z["channel_slots"][keep], z["channel_rows"][keep]
        if np.any((slots < 0) | (slots >= mask.shape[0]) | (rows < 0) | (rows >= mask.shape[1])):
            raise ValueError("Channel slots or rows fall outside the stored window statistics.")
        mask[slots, rows] = True
        selected[:, :, ~mask] = np.nan
        if "window_row_valid" in data:
            data["window_row_valid"] &= mask
    data.update(source_window_indices=source, window_times_s=times[source], row_labels=labels,
                window_mean=selected[:, 0], window_log_scale=selected[:, 1])
    return dict(n_windows=len(source), scope="Full source windows, including time outside shorter queries.",
                mapping="Match each token's window_indices value to source_window_indices.",
                validity="window_row_valid" if "window_row_valid" in data else "saved values, no row validity mask",
                window_log_scale="log1p(abs(window_scale))")


def _select_segments(z, manifest, data, requested, channels, regions):
    """Preserve the complete time context and map each selected token to a compact segment row."""
    source = z["segment_indices_flat"][data["token_indices"]]
    times = intervals(z["segment_times_s"], "segment_times_s")
    if (source.dtype.kind not in "iu" or source.ndim != 1 or len(times) != manifest["n_segments"]
            or np.any((source < 0) | (source >= len(times)))):
        raise ValueError("Invalid encoding segment mapping.")
    rows, indices = np.unique(source, return_inverse=True)
    data.update(segment_indices=indices, source_segment_indices=rows, segment_times_s=times[rows])
    if "segment_stats" in requested:
        valid = z["segment_channel_valid"][rows]
        if channels is not None:
            valid &= np.isin(z["channel_names"], channels)
        if regions is not None:
            valid &= np.isin(z["channel_regions"], regions)
        data["segment_channel_valid"] = valid
        for field in ("segment_mean", "segment_scale"):
            data[field] = np.where(valid, z[field][rows], np.nan)
    return {"n_segments": len(rows), "scope": "Full encoder segments, including time outside shorter selections.",
            "mapping": "Index segment_times_s and any [segment, channel] statistics with segment_indices per token."}


def select_neural_tokens(bundle_dir, output_npz_path, *, trials_npz_path=None, trial_ids=None, trial_window_s=None,
                         time_range_s=None, time_mode="overlap", sync_points_s=None, max_residual_s=0.01,
                         channels=None, regions=None, roi_npz_path=None, support_npz_path=None, representation="ids",
                         trial_match="auto"):
    if time_mode not in ("overlap", "center", "contained"):
        raise ValueError("time_mode must be overlap, center or contained.")
    if roi_npz_path and (channels is not None or regions is not None):
        raise ValueError("Choose a voxel ROI for volumes or channels/regions for sensors.")
    if support_npz_path and not roi_npz_path:
        raise ValueError("A support mask requires roi_npz_path.")
    if not trials_npz_path and (trial_window_s is not None or sync_points_s is not None):
        raise ValueError("trial_window_s and sync_points_s require trials_npz_path.")
    if trial_match not in ("auto", "id", "time") or (trial_match != "auto" and not trials_npz_path):
        raise ValueError("Use trial_match='auto', or supply trials_npz_path with 'id' or 'time'.")
    requested = representation if isinstance(representation, list) else [representation]
    valid = ("ids", "prequant", "codevec", "encoder_features", "decoder_features", "side_info", "segment_stats")
    if not requested or any(name not in valid for name in requested):
        raise ValueError(f"Choose a representation or a nonempty list from {', '.join(valid)}.")
    root = Path(bundle_dir).expanduser().resolve()
    manifest = read_manifest(root)
    if manifest.get("schema_version") == "neurotoken_dataset_v1":
        raise ValueError("Supply a NeuralBundle. Use import_brainrosetta_session first, then pass its bundle_dir.")
    if "segment_stats" in requested and not manifest.get("n_segments"):
        raise ValueError("No archived segment_stats in this bundle. For native sensor bundles request side_info.")
    if "side_info" in requested and manifest.get("n_segments"):
        raise ValueError("Select segment_stats for this archive. Window side_info requires a native sensor bundle.")
    if manifest.get("clock_source") == "trial_order" and (trials_npz_path or time_range_s is not None):
        raise ValueError("Trial order has no physical time anchor. Use trial_ids or encode with window_times_s.")
    if manifest["entry"].endswith("fmri_static") and (trials_npz_path or time_range_s is not None):
        raise ValueError("Static fMRI summarizes the entire run. Use dynamic fMRI for time or trial queries.")
    clock = fit_clock(sync_points_s, max_residual_s)
    report = {"status": "ok", "bundle_dir": str(root), "entry": manifest["entry"],
              "time_mode": time_mode, "representation": representation}
    if "tr_s" in manifest and "t_start_s" in manifest:
        report.update(tr_s=manifest["tr_s"], t_start_s=manifest["t_start_s"],
                      time_origin_source=manifest.get("time_origin_source", "unknown"))
    filters = {"time_range_s": time_range_s, "trial_window_s": trial_window_s,
               "channels": channels, "regions": regions}
    for key, path in (("trials", trials_npz_path), ("roi", roi_npz_path), ("support", support_npz_path)):
        if path:
            filters[key] = str(Path(path).expanduser().resolve())
    data = {key: manifest[key] for key in ("space", "xyz_unit", "patch_shape", "grid_shape", "affine", "clock_source", "normalization_scope",
                                              "tr_s", "t_start_s", "time_origin_source", "run_shape")
            if key in manifest}
    with open_npz(bundle_file(root, manifest, "tokens_and_side.npz")) as z:
        times = intervals(z["token_times_s_flat"], "token_times_s_flat")
        match_times = times
        if time_mode == "center" and "token_centers_s_flat" in z:
            # v1 centers refer to first/last observed samples, before extension to half-open coverage.
            match_times = np.broadcast_to(z["token_centers_s_flat"][:, None], times.shape)
        coords = z["coordinates_flat"]
        offsets = z["block_token_offsets"]
        n = len(times)
        if (n != manifest["total_tokens"] or len(coords) != n or len(z["ids_flat"]) != n
                or offsets.shape != (manifest["n_windows"], manifest["blocks_per_window"] + 1)
                or offsets[0, 0] != 0 or offsets[-1, -1] != n or (np.diff(offsets, axis=1) < 0).any()
                or not np.array_equal(offsets[1:, 0], offsets[:-1, -1])):
            raise ValueError("Inconsistent token counts or block offsets in bundle.")
        lengths = np.diff(offsets, axis=1)
        blocks = np.repeat(np.tile(np.arange(lengths.shape[1]), len(lengths)), lengths.ravel())
        windows = np.repeat(np.arange(len(lengths)), lengths.sum(axis=1))
        ok = np.ones(n, bool)
        if channels is not None or regions is not None:
            ok &= sensor_matches(z, manifest, coords, blocks, channels=channels, regions=regions)
        if roi_npz_path:
            inside, valid, report["roi"] = volume_overlap(z, manifest, coords, roi_npz_path, support_npz_path)
            ok &= inside > 0
        limit = _pair(time_range_s, "time_range_s") if time_range_s is not None else None
        window_ids = z.get("window_trial_id")
        if trials_npz_path:
            trials, bounds, report["clock"] = read_trials(trials_npz_path, trial_window_s, clock, trial_ids)
            labels = trials["trial_id"].astype(str)
            data.update(trials, trial_times_s=bounds)
            # Clip the query intervals before matching. A wide token must not bridge disjoint filters.
            clipped = bounds if limit is None else np.column_stack((
                np.maximum(bounds[:, 0], limit[0]), np.minimum(bounds[:, 1], limit[1])))
            if trial_match == "id" and window_ids is None:
                raise ValueError("The bundle has no window_trial_id. Use trial_match='time' on a shared clock.")
            if (trial_match == "time" and window_ids is not None
                    and manifest.get("clock_source") in (None, "", "unknown")):
                raise ValueError("Ignoring window_trial_id requires a bundle with a documented shared clock.")
            if window_ids is None or trial_match == "time":
                report["trial_match"] = "time"
                if window_ids is not None:
                    report["trial_scope"] = "Time only. Matches may cross window_trial_id boundaries."
                matches = list(_time_rows(match_times, ok, clipped, time_mode))
            else:
                report["trial_match"] = "id"
                report["unmatched_trial_ids"] = int(np.count_nonzero(~np.isin(labels, window_ids)))
                if report["unmatched_trial_ids"]:
                    report["trial_scope"] = ("Use IDs from window_trial_id. For independent event IDs on a shared "
                                             "physical clock, trial_match='time' ignores window IDs.")
                matches = list(_epoch_matches(labels, clipped, window_ids, offsets, match_times, ok, time_mode))
        elif trial_ids is not None or window_ids is not None:
            if window_ids is None:
                raise ValueError("Supply trials_npz_path or encode pre-sliced windows with trial_id.")
            try:
                keep = filter_ids(window_ids, trial_ids)
            except ValueError as exc:
                raise ValueError(f"{exc} Inspect trial_id_examples with inspect_neural_bundle.") from exc
            labels = np.array(list(dict.fromkeys(window_ids[keep])))
            data["trial_id"] = labels
            matches = list(_epoch_matches(labels, [limit] * len(labels), window_ids, offsets, match_times, ok, time_mode))
        else:
            matches = None
            chosen = np.flatnonzero(ok) if limit is None else next(_time_rows(match_times, ok, [limit], time_mode))

        if matches is not None:
            # Sparse trial-to-token mapping. A token shared by trials has one feature row.
            counts = np.array([len(m) for m in matches], dtype=np.int64)
            chosen, inverse = np.unique(np.concatenate(matches), return_inverse=True)
            data.update(trial_offsets=np.r_[0, counts.cumsum()], trial_token_indices=inverse.reshape(-1))
            report.update(n_trials=len(counts), empty_trials=int((counts == 0).sum()),
                          trial_token_pairs=int(counts.sum()))
        data.update(token_indices=chosen, ids=z["ids_flat"][chosen], token_times_s=times[chosen],
                    coordinates=coords[chosen], window_indices=windows[chosen], block_indices=blocks[chosen])
        source_windows = np.unique(windows[chosen])
        data["source_window_indices"] = source_windows
        if "window_times_s" in z:
            data["window_times_s"] = z["window_times_s"][source_windows]
        source_bounds = resampling_bounds(z, manifest)
        if source_bounds is not None:
            data["window_source_times_s"] = source_bounds[source_windows]
            report["encoding_context"] = dict(bounds="window_source_times_s",
                                               reference="Full source windows including resampling.")
        if window_ids is not None:
            data["window_trial_id"] = window_ids[source_windows]
        for key, field in (("window_partial", "n_partial_windows"), ("window_incomplete", "incomplete_windows")):
            if key in z:
                data[key] = z[key][source_windows]
                report[field] = int(data[key].sum())
        if "window_sample_id" in z:
            for key in ("window_sample_id", "window_split", "window_event_value",
                        "window_event_onset_s", "window_event_end_s", "window_requested_times_s"):
                if key in z:
                    data[key] = z[key][source_windows]
            data["token_centers_s"] = z["token_centers_s_flat"][chosen]
            data.update({key: manifest[key] for key in ("session_id", "subject_id", "asset_sha256")})
        if "token_sensor_bits" in z:
            data["token_sensor_bits"] = z["token_sensor_bits"][chosen]
            data.update({key: z[key] for key in z if key.startswith("channel_")})
        if "volume_placement" in manifest and "patch_shape" in manifest:
            placement = manifest["volume_placement"]
            src = np.array(placement["source"])
            shift = src[:, 0] - np.array(placement["destination"])[:, 0]
            size = np.asarray(manifest["patch_shape"][1:])
            start = data["coordinates"][:, 1:] * size + shift
            data["voxel_bounds"] = np.stack([np.maximum(start, src[:, 0]), np.minimum(start + size, src[:, 1])], axis=2)
        if "frame_pairs" in z:
            data["frame_pairs"] = z["frame_pairs"][windows[chosen]]
        if roi_npz_path:
            data.update(roi_voxel_count=inside[chosen], valid_voxel_count=valid[chosen])
        if manifest.get("n_segments"):
            report["encoding_context"] = _select_segments(z, manifest, data, requested, channels, regions)
        for name in dict.fromkeys(requested):
            if name in ("ids", "segment_stats"):
                continue
            if name == "side_info":
                report["side_info"] = _select_side(z, manifest, data, channels, regions)
                continue
            if name == "codevec" and "codebook_normalized" in z:
                from ..brainrosetta.archive import lookup

                data[name] = lookup(z["codebook_normalized"], data["ids"])
            else:
                features = np.load(bundle_file(root, manifest, name + "_flat.npy"), mmap_mode="r")
                if len(features) != n:
                    raise ValueError(f"{name} count does not match token count.")
                data[name] = features[chosen]
    report["n_tokens"] = len(chosen)
    report["readout"] = dict(input="selection_npz_path", layout="mean",
                             unit="trial" if matches is not None else "source window",
                             observations=len(matches) if matches is not None else len(source_windows))
    report["output_npz_path"] = save_result(output_npz_path, **data, selection_json=json.dumps(dict(report, filters=filters)))
    return report


def selection_rows(z):
    """View a selection as one sequence of token rows per trial or source window."""
    if "selection_json" not in z or "window_times_s" not in z:
        raise ValueError("Supply a select_neural_tokens export with source window times. Re-export older selections.")
    meta = json.loads(z["selection_json"].item())
    windows = z["window_indices"]
    source = z["source_window_indices"]
    if (not len(windows) or windows.shape != (len(z["ids"]),) or windows.dtype.kind not in "iu"
            or np.any(windows[1:] < windows[:-1]) or not np.array_equal(source, np.unique(windows))):
        raise ValueError("Expected a nonempty selection with ordered source window indices.")
    local = np.searchsorted(source, windows)
    times = intervals(z["window_times_s"])
    if len(times) != len(source):
        raise ValueError("Source windows and selection clocks disagree.")
    view = {}
    if "trial_id" in z:
        tokens, offsets = z["trial_token_indices"], z["trial_offsets"]
        if (tokens.ndim != 1 or tokens.dtype.kind not in "iu" or (tokens < 0).any() or (tokens >= len(windows)).any()
                or offsets.shape != (len(z["trial_id"]) + 1,) or offsets.dtype.kind not in "iu"
                or offsets[0] != 0 or offsets[-1] != len(tokens) or (offsets[1:] <= offsets[:-1]).any()):
            raise ValueError("Invalid trial membership or empty trials. Select nonempty trials before readout.")
        view["window_trial_id"] = z["trial_id"]
        if "trial_times_s" in z:
            times = intervals(z["trial_times_s"])
        else:
            first = local[tokens[offsets[:-1]]]
            if not np.array_equal(local[tokens], np.repeat(first, np.diff(offsets.astype(np.int64)))):
                raise ValueError("Multiple source windows for a trial. Supply an explicit trial table with times.")
            times = times[first]
    else:
        tokens = slice(None)
        offsets = np.r_[0, np.cumsum(np.bincount(local))]
    if len(times) + 1 != len(offsets):
        raise ValueError("Expected one interval for each selected observation.")
    view.update(window_times_s=times, source_times_s=z["window_times_s"], window_token_offsets=offsets,
                coordinates_flat=z["coordinates"][tokens],
                ids_flat=z["ids"][tokens], source_indices=local[tokens])
    if "segment_indices" in z:
        view.update(segment_indices_flat=z["segment_indices"][tokens], segment_times_s=z["segment_times_s"])
    stages = ["ids"]
    for stage in ("encoder_features", "prequant", "codevec", "decoder_features"):
        if stage in z:
            stages.append(stage)
            view[stage] = z[stage][tokens]
    for field in ("segment_mean", "segment_scale", "segment_channel_valid", "window_source_times_s", "window_mean",
                  "window_log_scale", "window_row_valid"):
        if field in z:
            view[field] = z[field]
    return dict(entry=meta["entry"], n_partial_windows=meta.get("n_partial_windows", 0),
                encoding_context=meta.get("encoding_context", {}),
                incomplete_windows=meta.get("incomplete_windows", 0), normalization_scope=str(z.get("normalization_scope", "")),
                clock_source=str(z.get("clock_source", "unknown")),
                session_id=str(z.get("session_id", "")), representations_saved=stages, selection=True), view
