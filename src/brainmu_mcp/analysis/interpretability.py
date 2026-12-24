from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import brainmu_tokenizer_v2 as bt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from brainmu_tokenizer_v2._vendor.data.registry import registry
from scipy import signal as sp_signal
from sklearn.cluster import KMeans

from ..array_io import open_npz
from ..braintoken.runtime import ModelRuntime, get_runtime
from ..plot_style import PALETTE, apply_pub_style, despine
from ..representations.bundle import bundle_file, check_tokenizer, read_manifest
from ..representations.spatial import sensor_matches
from .neuro_standard import _anatomical_roi_groups
from .preprocessing import EEG_PHYSIOLOGICAL_BANDS
from .stages import assign_stages, window_axis
from .window_cv import match_target_rows, target_fields


def _characterize_physical_waveform(tr_uv: np.ndarray, fs: float) -> dict[str, Any]:
    """Compute dominant physiological band, peak frequency Hz, and RMS amplitude uV of a decoded waveform snippet."""
    x = tr_uv - np.mean(tr_uv)
    rms_uv = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    if x.size < 16 or fs <= 0:
        return {"rms_uv": round(rms_uv, 2), "peak_freq_hz": 0.0, "dominant_band": "Broadband", "descriptive_name": f"Broadband ({rms_uv:.1f} uV)"}
    fq, psd = sp_signal.welch(x, fs=fs, nperseg=min(len(x), max(32, int(round(fs)))))
    # Use 1/f-compensated spectrum (f * PSD) to identify true oscillatory rhythm above aperiodic 1/f background
    w_psd = fq * psd
    osc_sel = (fq >= 3.0) & (fq <= min(45.0, 0.45 * fs))
    peak_hz = float(fq[osc_sel][np.argmax(w_psd[osc_sel])]) if osc_sel.any() else 0.0
    best_band = "Broadband"
    best_e = -1.0
    for bname, b0, b1 in EEG_PHYSIOLOGICAL_BANDS:
        if bname == "Delta":
            continue
        bsel = (fq >= b0) & (fq < min(b1, 0.45 * fs))
        if bsel.any():
            e = float(np.mean(w_psd[bsel]))
            if e > best_e:
                best_e = e
                best_band = bname
    return {
        "rms_uv": round(rms_uv, 2),
        "peak_freq_hz": round(peak_hz, 1),
        "dominant_band": best_band,
        "descriptive_name": f"{best_band}-dominant ({peak_hz:.0f} Hz, {rms_uv:.1f} uV)",
    }


def _region_features(z, manifest, prequant, coords, blocks, cells, patch_height):
    """Average only observed tokens in patches touching a region, once per region."""
    labels = manifest.get("row_labels", [])
    if "channel_regions" in z:
        source = "channel_regions"
        regions = {}
        for name, row in zip(z["channel_regions"], z["channel_rows"]):
            if name:
                regions.setdefault(str(name), []).append(int(row))
    elif manifest["entry"] == "human/eeg" and labels:
        source = "EEG channel-name heuristic"
        regions = _anatomical_roi_groups(labels, np.ones(len(labels), bool))
    else:
        source, regions = "all tokens", {}
    if not regions:
        source, regions = "all tokens", {"All Tokens": list(range(len(labels)))}

    offsets = z["window_token_offsets"]
    means = {}
    focus = None
    for name, rows in regions.items():
        if source == "channel_regions":
            mask = sensor_matches(z, manifest, coords, blocks, regions=[name])
        elif source == "all tokens":
            mask = np.ones(len(coords), dtype=bool)
        elif "token_sensor_bits" in z:
            channels = z["channel_names"][np.isin(z["channel_rows"], rows)]
            mask = sensor_matches(z, manifest, coords, blocks, channels=channels.tolist())
        else:
            mask = np.isin(cells, np.asarray(rows) // patch_height)
        if not mask.any():
            continue
        if focus is None:
            focus = mask
        values = np.full((len(offsets) - 1, prequant.shape[1]), np.nan, dtype=np.float32)
        for w, (a, b) in enumerate(zip(offsets, offsets[1:])):
            if mask[a:b].any():
                values[w] = prequant[a:b][mask[a:b]].mean(axis=0)
        means[name] = values
    if focus is None:
        raise ValueError("No observed tokens in the labeled regions.")
    return means, focus, regions[next(iter(means))], source


def interpret_task_representations(
    bundle_dir: str | Path,
    output_dir: str | Path,
    *,
    targets_npz_path: str | Path | None = None,
    stages: list[dict[str, Any]] | str | None = None,
    n_token_clusters: int = 4,
    runtime: ModelRuntime | None = None,
) -> dict[str, Any]:
    """Compare patch features with targets. Stages use seconds since the first window start."""
    if n_token_clusters < 1:
        raise ValueError("n_token_clusters must be positive.")
    bdir = Path(bundle_dir).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(bdir)
    entry_key = manifest["entry"]
    row_labels: list[str] = manifest.get("row_labels", [])
    patch = manifest.get("patch_shape") or registry()[entry_key].patch
    preq_flat = np.load(bundle_file(bdir, manifest, "prequant_flat.npy"), mmap_mode="r")
    codevec_flat = np.load(bundle_file(bdir, manifest, "codevec_flat.npy"), mmap_mode="r")
    with open_npz(bundle_file(bdir, manifest, "tokens_and_side.npz")) as tz:
        coords_flat = tz["coordinates_flat"]
        token_times = tz["token_times_s_flat"]
        win_offsets = tz["window_token_offsets"]
        block_offsets = tz["block_token_offsets"]
        grid_shape = tuple(int(x) for x in tz["grid_shape"])
        win_times = tz["window_times_s"]
        n_w = len(win_times)
        n_blocks = block_offsets.shape[1] - 1
        counts = np.diff(block_offsets, axis=1)
        n = len(coords_flat)
        if (not n or n_w != manifest.get("n_windows", n_w) or block_offsets.shape[0] != n_w
                or win_offsets.shape != (n_w + 1,) or win_offsets[0] != 0 or win_offsets[-1] != n
                or not np.array_equal(win_offsets[:-1], block_offsets[:, 0])
                or not np.array_equal(win_offsets[1:], block_offsets[:, -1]) or (counts < 0).any()
                or len(preq_flat) != n or len(codevec_flat) != n or token_times.shape != (n, 2)):
            raise ValueError("Inconsistent window or token counts in NeuralBundle.")

        # Row coordinates restart at zero for each encoder block.
        flat_blocks = np.repeat(np.arange(counts.size), counts.ravel())
        blocks = flat_blocks % n_blocks
        cells = blocks * grid_shape[0] + coords_flat[:, 0] if len(grid_shape) == 2 else np.zeros(n, int)
        roi_features, focus_mask, primary_rows, roi_source = _region_features(
            tz, manifest, preq_flat, coords_flat, blocks, cells, patch[0]
        )
        # A physical scale alone can also refer to tesla, counts or arbitrary units.
        volts = entry_key.endswith("/eeg") or entry_key == "monkey/ieeg" or (
            entry_key == "human/ieeg" and "channel_groups" in tz and np.all(tz["channel_groups"] == "ieeg")
        )
        decode_uv = volts and "physical_scale" in tz and "physical_offset" in tz
        if decode_uv:
            ids_flat, token_masks, obs_masks = tz["ids_flat"], tz["token_masks"], tz["obs_masks"]
            phys_scale, phys_offset = tz["physical_scale"], tz["physical_offset"]

    origin = win_times[0, 0]
    w_mids = (win_times - origin).mean(axis=1)
    roi_names = list(roi_features)
    row_cell_activity = np.full((int(cells.max()) + 1, n_w), np.nan, dtype=np.float32)
    global_tok_mean = preq_flat.mean(axis=0)
    for w, (a, b) in enumerate(zip(win_offsets, win_offsets[1:])):
        for rc in np.unique(cells[a:b]):
            local_mean = preq_flat[a:b][cells[a:b] == rc].mean(axis=0)
            row_cell_activity[rc, w] = np.linalg.norm(local_mean - global_tok_mean)

    # Correlate only windows with observed tokens for this region.
    parsed_stages: list[dict] | None = json.loads(stages) if isinstance(stages, str) else stages
    region_target_corr: dict[str, dict[str, float]] = {}
    if targets_npz_path:
        with np.load(Path(targets_npz_path).expanduser(), allow_pickle=False) as tz_t:
            match_target_rows(bdir, manifest, win_times, tz_t)
            if parsed_stages is None and "stage_json" in tz_t:
                parsed_stages = json.loads(str(np.asarray(tz_t["stage_json"]).item()))
            t_meta = target_fields(tz_t)
            for t_key, info in t_meta.items():
                if info.get("kind") == "classification":
                    continue
                yv = np.asarray(tz_t[t_key], dtype=np.float64)
                if yv.ndim not in (1, 2) or len(yv) != n_w:
                    raise ValueError(f"Expected {t_key} to have {n_w} windows, got {yv.shape}.")
                lbl = str(info.get("label", t_key))
                region_target_corr[lbl] = {}
                for r_name, values in roi_features.items():
                    valid = np.isfinite(values).all(axis=1) & np.isfinite(yv.reshape(n_w, -1)).all(axis=1)
                    if valid.sum() < 2:
                        continue
                    xr = values[valid].astype(np.float64)
                    xr -= xr.mean(axis=0)
                    y1 = yv[valid] - yv[valid].mean(axis=0)
                    if y1.ndim > 1:
                        u, sv, _ = np.linalg.svd(y1, full_matrices=False)
                        y1 = u[:, 0] * sv[0]
                    den = np.linalg.norm(xr.T @ xr, ord="fro") * (y1 @ y1)
                    if den > 0:
                        region_target_corr[lbl][r_name] = round(float(np.sum((xr.T @ y1) ** 2) / den), 4)

    # Tokens within one window can belong to different stages.
    focus_times = (token_times[focus_mask] - origin).mean(axis=1)
    token_stage, stage_names = assign_stages(focus_times, parsed_stages)
    focus_cvec = codevec_flat[focus_mask]
    focus_blocks = flat_blocks[focus_mask]
    k_clust = min(n_token_clusters, len(focus_cvec), max(2, len(focus_cvec) // 20))
    km = KMeans(n_clusters=k_clust, random_state=42, n_init=10)
    clust_ids = km.fit_predict(focus_cvec)

    cluster_stage_dist: dict[str, dict[str, float]] = {}
    cluster_exemplars = {}
    totals = np.bincount(focus_blocks, minlength=counts.size)
    for cid in range(k_clust):
        c_key = f"Template #{cid + 1}"
        cluster_stage_dist[c_key] = {}
        for si, sname in enumerate(stage_names):
            st_tok_mask = token_stage == si
            if st_tok_mask.any():
                frac = (clust_ids[st_tok_mask] == cid).mean()
                cluster_stage_dist[c_key][sname] = round(float(frac) * 100.0, 2)
        hits = np.bincount(focus_blocks[clust_ids == cid], minlength=counts.size)
        if hits.any():
            flat = int(np.argmax(hits / np.maximum(1, totals)))
            cluster_exemplars[cid] = divmod(flat, n_blocks)

    exemplar_traces_uv: list[tuple[str, np.ndarray, float]] = []
    template_physical_profiles: dict[str, dict[str, Any]] = {}
    if decode_uv:
        fs_sel = float(manifest["selected_rate_hz"])
        rt = runtime or get_runtime()
        with rt.lock:
            tok = rt.get_tokenizer(entry_key)
            check_tokenizer(manifest, tok.sha256)
            decoded_per_cid = {}
            rows_per_block = grid_shape[0] * patch[0]
            for cid, (ew, block) in cluster_exemplars.items():
                a0, b0 = block_offsets[ew, block:block + 2]
                obs = obs_masks[ew, block].copy()
                first_row = block * rows_per_block
                exemplar_cells = cells[focus_mask][(focus_blocks == ew * n_blocks + block) & (clust_ids == cid)]
                candidates = [i for i in primary_rows if i // patch[0] in exemplar_cells
                              and obs[0, i - first_row].any()]
                if not candidates:
                    continue
                row = candidates[0]
                pick_ch = row - first_row
                enc_blk = bt.Encoded(
                    entry=entry_key,
                    ids=torch.from_numpy(ids_flat[a0:b0].copy()),
                    token_mask=torch.from_numpy(token_masks[ew, block].copy()),
                    grid=grid_shape,
                    coordinates=torch.from_numpy(coords_flat[a0:b0].copy()),
                    prequant=torch.zeros((b0 - a0, preq_flat.shape[1]), dtype=torch.float32),
                )
                rec_n = tok.decode([enc_blk], masks=[obs])[0]
                phys_v = rec_n.astype(np.float64) * phys_scale[ew, block] + phys_offset[ew, block]
                tr_uv = phys_v[0, pick_ch, obs[0, pick_ch]] * 1e6
                ch_lbl = row_labels[row]
                prof = _characterize_physical_waveform(tr_uv, fs_sel)
                template_physical_profiles[f"Template #{cid + 1}"] = {
                    "exemplar_window_idx": ew,
                    "exemplar_block_idx": block,
                    "exemplar_time_s": round(float(w_mids[ew]), 2),
                    "channel": ch_lbl,
                    **prof,
                }
                decoded_per_cid[cid] = (tr_uv, ch_lbl, ew)

        def stage_range(cid):
            shares = cluster_stage_dist[f"Template #{cid+1}"]
            return max(shares.values()) - min(shares.values()) if shares else 0

        for cid in sorted(decoded_per_cid, key=stage_range, reverse=True)[:2]:
            tr_uv, ch_lbl, ew = decoded_per_cid[cid]
            shares = cluster_stage_dist[f"Template #{cid+1}"]
            peak_stage = max(shares, key=shares.get) if shares else "No matched stage"
            desc = template_physical_profiles[f"Template #{cid+1}"]["descriptive_name"]
            exemplar_traces_uv.append((f"T#{cid+1} {desc} [{peak_stage}, {ch_lbl}]", tr_uv, fs_sel))

    fig_path = out_p / "representation_interpretability.png"
    _render_interpretability_figure(
        fig_path=fig_path,
        row_cell_activity=row_cell_activity,
        w_mids=w_mids,
        stages=parsed_stages,
        region_target_corr=region_target_corr,
        roi_names=roi_names,
        cluster_stage_dist=cluster_stage_dist,
        stage_names=stage_names,
        template_profiles=template_physical_profiles,
        exemplar_traces_uv=exemplar_traces_uv,
    )

    report = {
        "status": "ok",
        "entry": entry_key,
        "primary_token_cluster_roi": roi_names[0],
        "stage_origin_s": float(origin),
        "region_source": roi_source,
        "region_observed_windows": {name: int(np.isfinite(v).all(axis=1).sum()) for name, v in roi_features.items()},
        "stage_token_counts": {name: int((token_stage == i).sum()) for i, name in enumerate(stage_names)},
        "unassigned_tokens": int((token_stage < 0).sum()),
        "analysis_context": {
            "patch_shape": list(patch),
            "stage_assignment": "Primary-region token midpoints in [start_s, end_s) relative to stage_origin_s.",
            "physical_meaning_of_concepts": {
                "one_brainmu_token": "A patch of observed input values. Its shape follows the tokenizer axes.",
                "waveform_template_cluster": (
                    "K-means groups of codebook vectors. Voltage profiles summarize a channel from an exemplar window."
                ),
                "region_attribution_cka": (
                    "Linear CKA compares per-window patch means with a scalar target or its first principal component. "
                    "A patch touching several sensor groups contributes to each group and can mix their signals."
                ),
            },
        },
        "region_by_variable_attribution_cka": region_target_corr,
        "waveform_template_physical_profiles": template_physical_profiles,
        "discrete_token_pattern_stage_share_pct": cluster_stage_dist,
        "figure_path": str(fig_path),
    }
    report["report_path"] = str(out_p / "interpretability_report.json")
    (out_p / "interpretability_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _render_interpretability_figure(
    *,
    fig_path: Path,
    row_cell_activity: np.ndarray,
    w_mids: np.ndarray,
    stages: list[dict] | None,
    region_target_corr: dict[str, dict[str, float]],
    roi_names: list[str],
    cluster_stage_dist: dict[str, dict[str, float]],
    stage_names: list[str],
    template_profiles: dict[str, dict[str, Any]],
    exemplar_traces_uv: list[tuple[str, np.ndarray, float]],
) -> None:
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=160)

    # Panel A: Spatiotemporal Token Deviation Map [RowCells x Time]
    ax = axes[0, 0]
    edges, label = window_axis(w_mids)
    im = ax.pcolormesh(edges, np.arange(len(row_cell_activity) + 1) - 0.5, row_cell_activity, cmap="YlGnBu")
    ax.invert_yaxis()
    if stages and len(w_mids) > 1 and (np.diff(w_mids) > 0).all():
        for edge in {float(st[k]) for st in stages for k in ("start_s", "end_s")}:
            if edges[0] <= edge <= edges[-1]:
                ax.axvline(edge, color=PALETTE["vermilion"], ls="--", lw=0.7)
    ax.set_xlabel(label)
    ax.set_ylabel("Token row patch across blocks")
    ax.set_title("A. Spatiotemporal Token Modulation Map")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Token Shift ||Δz||")

    # Panel B: Brain Region x Behavioral Variable Attribution Heatmap
    ax = axes[0, 1]
    if region_target_corr:
        v_names = list(region_target_corr.keys())
        mat = np.array([[region_target_corr[vn].get(rn, np.nan) for vn in v_names] for rn in roi_names])
        im_b = ax.imshow(mat, aspect="auto", cmap="OrRd")
        ax.set_xticks(np.arange(len(v_names)))
        ax.set_xticklabels(v_names, rotation=22, ha="right")
        ax.set_yticks(np.arange(len(roi_names)))
        ax.set_yticklabels([r.split(" (")[0] for r in roi_names])
        for ri in range(len(roi_names)):
            for vi in range(len(v_names)):
                if not np.isfinite(mat[ri, vi]):
                    continue
                ax.text(vi, ri, f"{mat[ri, vi]:.2f}", ha="center", va="center", fontsize=8.0, color="black" if mat[ri, vi] < 0.6 * np.nanmax(mat) else "white")
        ax.set_title("B. Patch Groups and Target Variables")
        fig.colorbar(im_b, ax=ax, fraction=0.046, label="Region CKA")
    else:
        ax.text(0.5, 0.5, "Supply targets_npz_path for region x variable map", ha="center", va="center")
        ax.set_axis_off()

    # Panel C: Discrete Token Pattern Enrichment Across Task Stages
    ax = axes[1, 0]
    p_keys = list(cluster_stage_dist.keys())
    x_tick_lbls = [
        f"T#{i+1}\n{template_profiles[pk]['dominant_band']}\n({template_profiles[pk]['rms_uv']:.0f} uV)"
        if pk in template_profiles
        else pk
        for i, pk in enumerate(p_keys)
    ]
    xp = np.arange(len(p_keys))
    stage_names = [name for name in stage_names if name in cluster_stage_dist[p_keys[0]]]
    w = 0.8 / max(1, len(stage_names))
    s_cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["vermilion"], PALETTE["teal"]]
    for si, sname in enumerate(stage_names):
        vals = [cluster_stage_dist[pk].get(sname, 0.0) for pk in p_keys]
        off = (si - (len(stage_names) - 1) / 2.0) * w
        ax.bar(xp + off, vals, width=w * 0.9, color=s_cols[si % len(s_cols)], label=sname, alpha=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels(x_tick_lbls, fontsize=8.0)
    ax.set_ylabel("Token Share Within Stage (%)")
    ax.set_title("C. Token Cluster Share by Stage")
    if stage_names:
        ax.legend(loc="best", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "No tokens in the supplied stages", transform=ax.transAxes, ha="center")
    despine(ax)

    # Panel D: Decoded Physical Waveforms of Enriched Token Patterns
    ax = axes[1, 1]
    if exemplar_traces_uv:
        p_cols = [PALETTE["blue"], PALETTE["vermilion"]]
        for idx, (lbl, tr_uv, fs) in enumerate(exemplar_traces_uv):
            n_show = min(len(tr_uv), int(round(1.0 * fs)))
            t_s = np.arange(n_show) / max(fs, 1.0)
            tr_c = tr_uv[:n_show] - np.mean(tr_uv[:n_show])
            off = idx * (3.5 * float(np.std(tr_c) + 5.0))
            ax.plot(t_s, tr_c + off, lw=1.25, color=p_cols[idx % len(p_cols)], label=lbl)
        ax.set_xlabel("Time Within Exemplar Window (s)")
        ax.set_ylabel("Decoded Waveform (uV, stacked)")
        ax.set_title("D. Decoded Exemplar Windows")
        ax.legend(loc="upper right", fontsize=7.6)
    else:
        ax.text(0.5, 0.5, "No voltage waveform available", ha="center", va="center")
        ax.set_axis_off()
    despine(ax)

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
