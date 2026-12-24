from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.linalg import orthogonal_procrustes
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

from ..array_io import open_npz
from ..plot_style import PALETTE, apply_pub_style, despine
from ..representations.alignment import intervals
from ..representations.bundle import bundle_file
from .observations import paired_predictors
from .probe import _centered, _default_feature_tier, _load_neural_features
from .stages import assign_stages, window_axis
from .window_cv import match_target_rows


def _pca_3d(x: np.ndarray, smooth_sigma: float = 0.8) -> tuple[np.ndarray, list[float]]:
    xc = _centered(x, standardize=True)
    u, sv, _ = np.linalg.svd(xc, full_matrices=False)
    k = min(3, u.shape[1])
    coords = u[:, :k] * sv[:k]
    if k < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - k)))
    if smooth_sigma > 0 and len(coords) >= 5:
        coords = gaussian_filter1d(coords, sigma=smooth_sigma, axis=0)
    coords = coords / (np.linalg.norm(coords, axis=0, keepdims=True) + 1e-12)
    var_exp = ((sv**2) / max(float(np.sum(sv**2)), 1e-20))[:k].tolist()
    while len(var_exp) < 3:
        var_exp.append(0.0)
    return coords, [round(float(v), 4) for v in var_exp]


def _rdm(x: np.ndarray) -> tuple[np.ndarray, str]:
    x = x.astype(np.float64)
    if x.shape[1] == 1:
        # Cosine in one dimension only distinguishes signs.
        return np.abs(x - x.T), "absolute difference"
    xc = x - x.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(xc, axis=-1, keepdims=True)
    xn = np.divide(xc, norm, out=np.zeros_like(xc), where=norm > 0)
    distance = np.clip(1.0 - (xn @ xn.T), 0.0, 2.0)
    np.fill_diagonal(distance, 0.)
    return distance.round(12), "centered cosine distance"


def _rsa_spearman(rdm_a: np.ndarray, rdm_b: np.ndarray) -> float | None:
    tri = np.triu_indices(len(rdm_a), k=1)
    va, vb = rdm_a[tri], rdm_b[tri]
    if len(va) < 2 or np.ptp(va) == 0 or np.ptp(vb) == 0:
        return None
    r, _ = spearmanr(va, vb)
    return float(r) if np.isfinite(r) else None


def analyze_latent_trajectories(
    bundle_dir: str | Path,
    output_dir: str | Path,
    *,
    feature_tier: str = "auto",
    modalities_npz_path: str | Path | None = None,
    paired_npz_paths: dict[str, str] | None = None,
    stages: list[dict[str, Any]] | str | None = None,
    smooth_sigma: float = 0.8,
) -> dict[str, Any]:
    """Compute low-dimensional neural manifold trajectories and Procrustes/RSA geometric alignment with paired streams.

    paired_npz_paths maps stream names to numeric targets keyed by trial_id or physical window_times_s.
    Alternatively, supply a single modalities_npz_path with these fields.
      - modality_names: 1-D str array of stream names (e.g. ['Hand Kinematics', 'Eye Gaze', 'Visual Scene (SigLIP2)'])
      - stream_<idx>: [W, D_m] feature array aligned to the W windows of bundle_dir
      - trial_id or physical window_times_s in the NeuralBundle order
      - optional stage_json: [start_s, end_s) stages in seconds from the first window start
    """
    if paired_npz_paths is not None and modalities_npz_path is not None:
        raise ValueError("Choose either paired_npz_paths or modalities_npz_path.")
    bdir = Path(bundle_dir).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    chosen_tier = feature_tier
    if chosen_tier == "auto":
        chosen_tier = _default_feature_tier(bdir, prefer_decoder=True)
    x_neu, win_times, manifest = _load_neural_features(bdir, chosen_tier)
    win_times = intervals(win_times)
    n_w = len(x_neu)
    w_mids = (win_times - win_times[0, 0]).mean(axis=1)

    parsed_stages: list[dict] | None = json.loads(stages) if isinstance(stages, str) else stages
    paired_streams: dict[str, np.ndarray] = {}
    recording_ids = None
    if paired_npz_paths:
        with open_npz(bundle_file(bdir, manifest, "tokens_and_side.npz")) as bundle:
            recording_ids = bundle.get("recording_ids")
            paired_streams = paired_predictors(paired_npz_paths, bundle, manifest, recording_ids=recording_ids)
    elif modalities_npz_path:
        with np.load(Path(modalities_npz_path).expanduser(), allow_pickle=False) as mz:
            if parsed_stages is None and "stage_json" in mz:
                parsed_stages = json.loads(str(np.asarray(mz["stage_json"]).item()))
            m_names = [str(s) for s in np.asarray(mz["modality_names"]).reshape(-1).tolist()]
            if m_names:
                if len(set(m_names)) != len(m_names):
                    raise ValueError("Use distinct modality_names for each stream.")
                match_target_rows(bdir, manifest, win_times, mz)
                if len(np.unique(win_times, axis=0)) < n_w and (
                        "trial_id" not in mz or len(np.unique(mz["trial_id"])) != n_w):
                    raise ValueError("Repeated clocks require unique trial_id values.")
                with open_npz(bundle_file(bdir, manifest, "tokens_and_side.npz")) as bundle:
                    recording_ids = bundle.get("recording_ids")
                if "recording_ids" in mz:
                    if recording_ids is not None and not np.array_equal(recording_ids, mz["recording_ids"]):
                        raise ValueError("Match recording_ids to the reference rows.")
                    recording_ids = mz["recording_ids"]
            for idx, m_lbl in enumerate(m_names):
                values = np.asarray(mz[f"stream_{idx}"], dtype=np.float32)
                if values.ndim not in (1, 2) or not values.size or len(values) != n_w:
                    raise ValueError(f"Expected stream_{idx} to have {n_w} windows, got {values.shape}.")
                if not np.isfinite(values).all():
                    raise ValueError(f"Missing observations in stream_{idx}. Align complete windows before RSA.")
                paired_streams[m_lbl] = values

    if recording_ids is not None and recording_ids.shape != (n_w,):
        raise ValueError("Expected one recording_ids entry per window.")
    ordered = (manifest.get("clock_source") not in ("trial_order", "unknown")
               and (recording_ids is None or len(np.unique(recording_ids)) == 1)
               and np.all(np.diff(win_times[:, 0]) > 0) and np.all(np.diff(w_mids) > 0))
    if not ordered:
        if parsed_stages:
            raise ValueError("Timed stages require one ordered physical clock.")
        smooth_sigma = 0.
        w_mids = np.arange(n_w)

    neu_traj, neu_var_exp = _pca_3d(x_neu, smooth_sigma=smooth_sigma)
    neu_rdm, neu_metric = _rdm(x_neu)
    win_stage_idx, stage_labels = assign_stages(w_mids, parsed_stages)
    if not ordered:
        stage_labels = ["All windows"]

    # Pairwise RSA + Procrustes trajectory alignment against each paired modality
    rsa_results: dict[str, Any] = {}
    aligned_trajs: dict[str, np.ndarray] = {}
    min_sh = max(2, n_w // 8)
    shifts = range(min_sh, n_w - min_sh + 1) if ordered and manifest.get("clock_source") else ()

    for m_lbl, m_arr in paired_streams.items():
        m_arr2d = m_arr[:, None] if m_arr.ndim == 1 else m_arr
        m_rdm, metric = _rdm(m_arr2d)
        obs_rsa = _rsa_spearman(neu_rdm, m_rdm)
        null_mean = null_95 = pval = None
        if shifts and obs_rsa is not None:
            null = np.array([_rsa_spearman(neu_rdm, np.roll(m_rdm, sh, axis=(0, 1))) for sh in shifts])
            null_mean = round(float(null.mean()), 4)
            null_95 = round(float(np.percentile(null, 95)), 4)
            pval = round(float((np.sum(null >= obs_rsa) + 1) / (len(null) + 1)), 4)

        m_traj, _ = _pca_3d(m_arr2d, smooth_sigma=smooth_sigma)
        d_common = 3
        rot, _ = orthogonal_procrustes(m_traj[:, :d_common], neu_traj[:, :d_common])
        m_aligned = m_traj[:, :d_common] @ rot
        proc_dist = float(np.mean(np.linalg.norm(neu_traj[:, :d_common] - m_aligned, axis=-1)))
        aligned_trajs[m_lbl] = m_aligned

        rsa_results[m_lbl] = {
            "distance": metric,
            "rsa_spearman_r": round(obs_rsa, 4) if obs_rsa is not None else None,
            "time_shift_null_mean": null_mean,
            "time_shift_null_95th": null_95,
            "p_value": pval,
            "procrustes_mean_distance": round(proc_dist, 4),
        }

    np.savez_compressed(
        out_p / "trajectories_data.npz",
        neural_trajectory=neu_traj,
        **(dict(window_mid_s=w_mids, stage_origin_s=win_times[0, 0]) if ordered else dict(window_index=w_mids)),
        window_stage_idx=win_stage_idx,
        stage_labels=stage_labels,
        neural_rdm=neu_rdm,
        **{f"aligned_{i}": aligned_trajs[k] for i, k in enumerate(aligned_trajs)},
    )

    fig_path = out_p / "latent_trajectories.png"
    _render_trajectory_figure(
        fig_path=fig_path,
        neu_traj=neu_traj[:, :3],
        neu_var_exp=neu_var_exp,
        w_mids=w_mids,
        win_stage_idx=win_stage_idx,
        stage_labels=stage_labels,
        neu_rdm=neu_rdm,
        aligned_trajs=aligned_trajs,
        rsa_results=rsa_results,
        ordered=ordered,
        neu_metric=neu_metric,
    )

    report = {
        "status": "ok",
        "entry": manifest["entry"],
        "representation_used": chosen_tier,
        "n_windows": n_w,
        "stage_origin_s": float(win_times[0, 0]) if ordered else None,
        "stage_assignment": ("Window midpoints in [start_s, end_s) relative to stage_origin_s. Gaps have index -1."
                             if ordered else "Window indices only. Temporal smoothing disabled."),
        "neural_distance": neu_metric,
        "time_shift_control": ("Circular shifts in window order within one recording." if shifts else
                               "Disabled. Requires at least four ordered windows on one physical clock."),
        "stage_labels": stage_labels,
        "unassigned_windows": int((win_stage_idx < 0).sum()),
        "analysis_context": {
            "scope_and_purpose": "Compare neural states with paired streams on the same windows.",
            "concept_definitions": {
                "state_space_trajectory": "Each point represents one neural window.",
                "procrustes_alignment": "Rigid orthogonal rotation/reflection aligning a behavioral or visual 3D trajectory onto the neural 3D space without distorting internal geometry.",
                "rdm_and_rsa": "Spearman correlation of pairwise distances. Constant distances give undefined RSA.",
            },
            "exact_computation": (
                f"Standardized {chosen_tier} features across {n_w} windows for PCA. "
                f"Top axes explain {sum(neu_var_exp)*100:.1f}% of the variance. "
                f"Trajectory smoothing sigma is {smooth_sigma if n_w >= 5 else 0} windows. "
                "RSA uses the original features before projection or smoothing."
            ),
        },
        "neural_pca_variance_explained_top3": neu_var_exp,
        "cross_modal_rsa_and_procrustes": rsa_results,
        "figure_path": str(fig_path),
    }
    report["report_path"] = str(out_p / "latent_trajectories_report.json")
    (out_p / "latent_trajectories_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _render_trajectory_figure(
    *,
    fig_path: Path,
    neu_traj: np.ndarray,
    neu_var_exp: list[float],
    w_mids: np.ndarray,
    win_stage_idx: np.ndarray,
    stage_labels: list[str],
    neu_rdm: np.ndarray,
    aligned_trajs: dict[str, np.ndarray],
    rsa_results: dict[str, Any],
    ordered: bool,
    neu_metric: str,
) -> None:
    apply_pub_style()
    fig = plt.figure(figsize=(15.2, 9.6), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.38)
    st_palette = [PALETTE["slate"], PALETTE["blue"], PALETTE["vermilion"], PALETTE["teal"]]

    # Smooth spline helper for 3D & 2D trajectories
    if ordered and len(neu_traj) >= 6:
        t_idx = np.arange(len(neu_traj), dtype=np.float64)
        t_fine = np.linspace(0, len(neu_traj) - 1, len(neu_traj) * 6)
        spline_xyz = make_interp_spline(t_idx, neu_traj, k=min(3, len(neu_traj) - 1))(t_fine)
    else:
        spline_xyz = neu_traj

    # Panel A: 3D Neural State-Space Trajectory with floor shadow projection
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    z_floor = float(neu_traj[:, 2].min()) - 0.14 * float(np.ptp(neu_traj[:, 2]) + 0.2)
    if ordered:
        ax3d.plot(spline_xyz[:, 0], spline_xyz[:, 1], np.full(len(spline_xyz), z_floor), color="#E2E8F0", lw=1.2, ls="--")
        ax3d.plot(spline_xyz[:, 0], spline_xyz[:, 1], spline_xyz[:, 2], color="#64748B", lw=1.8, alpha=0.85)
    for si, slbl in enumerate(stage_labels):
        sel = win_stage_idx == si
        if sel.any():
            ax3d.scatter(
                neu_traj[sel, 0],
                neu_traj[sel, 1],
                neu_traj[sel, 2],
                s=40,
                color=st_palette[si % len(st_palette)],
                label=slbl,
                depthshade=True,
                edgecolors="white",
                linewidths=0.4,
            )
    if ordered:
        ax3d.scatter(*neu_traj[0], marker="^", s=85, color=PALETTE["navy"], label="Start")
        ax3d.scatter(*neu_traj[-1], marker="s", s=75, color=PALETTE["bad_red"], label="End")
    ax3d.set_zlim(z_floor, float(neu_traj[:, 2].max()) + 0.06)
    ax3d.view_init(elev=24, azim=-52)
    ax3d.xaxis.pane.set_facecolor((0.98, 0.99, 1.0, 0.7))
    ax3d.yaxis.pane.set_facecolor((0.98, 0.99, 1.0, 0.7))
    ax3d.zaxis.pane.set_facecolor((0.95, 0.97, 0.99, 0.85))
    ax3d.set_xlabel(f"PC1 ({neu_var_exp[0]*100:.1f}%)", labelpad=4)
    ax3d.set_ylabel(f"PC2 ({neu_var_exp[1]*100:.1f}%)", labelpad=4)
    ax3d.set_zlabel(f"PC3 ({neu_var_exp[2]*100:.1f}%)", labelpad=3)
    ax3d.set_title("A. Neural State-Space Trajectory" if ordered else "A. Neural States")
    ax3d.legend(loc="upper left", fontsize=7.4)

    # Panel B: Procrustes-Aligned Neural vs Top Behavioral/Visual Trajectory
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(w_mids, neu_traj[:, 0], "o-" if ordered else "o", ms=3.5, lw=1.7, color=PALETTE["navy"], label="brainµ Neural PC1")
    comp_cols = [PALETTE["vermilion"], PALETTE["teal"], PALETTE["purple"]]
    for ci, (m_lbl, m_tr) in enumerate(list(aligned_trajs.items())[:2]):
        if m_tr.shape[1] >= 1:
            ax.plot(w_mids, m_tr[:, 0], "s--" if ordered else "s", ms=3.2, lw=1.4, color=comp_cols[ci % len(comp_cols)], alpha=0.88, label=f"Aligned {m_lbl}")
    ax.set_xlabel("Time (s)" if ordered else "Window index")
    ax.set_ylabel("Procrustes-Aligned Latent Coordinate")
    ax.set_title("B. Neural and Aligned Coordinates")
    ax.legend(loc="best", fontsize=7.8)
    despine(ax)

    # Panel C: Neural Representational Dissimilarity Matrix (RDM)
    ax = fig.add_subplot(gs[1, 0])
    edges, label = window_axis(w_mids)
    if not ordered:
        label = "Window index"
    # Avoid a second full W x W coordinate mesh for regular grids.
    if np.allclose(np.diff(edges), edges[1] - edges[0], rtol=0, atol=1e-6):
        im = ax.imshow(neu_rdm, cmap="magma", origin="lower", extent=[edges[0], edges[-1]] * 2)
    else:
        im = ax.pcolormesh(edges, edges, neu_rdm, cmap="magma")
    ax.set_xlabel(label)
    ax.set_ylabel(label)
    ax.set_title("C. Neural Dissimilarity Matrix (RDM)")
    fig.colorbar(im, ax=ax, fraction=0.046, label=neu_metric)

    # Panel D: Cross-Modal RSA Summary
    ax = fig.add_subplot(gs[1, 1])
    if rsa_results:
        m_keys = list(rsa_results.keys())
        obs_r = np.asarray([rsa_results[k]["rsa_spearman_r"] for k in m_keys], dtype=float)
        null_r = np.asarray([rsa_results[k]["time_shift_null_mean"] for k in m_keys], dtype=float)
        yp = np.arange(len(m_keys))
        h = 0.35
        ax.barh(yp + h / 2, obs_r, height=h, color=PALETTE["teal"], label="Observed RSA (Spearman r)")
        if np.isfinite(null_r).any():
            ax.barh(yp - h / 2, null_r, height=h, color=PALETTE["light_gray"], edgecolor=PALETTE["slate"], label="Time-Shift Null Mean")
        ax.axvline(0.0, color="#334155", lw=0.8)
        ax.set_yticks(yp)
        ax.set_yticklabels(m_keys)
        ax.invert_yaxis()
        ax.set_xlabel("Representational Geometry Similarity (RSA r)")
        ax.set_title("D. Geometry Consistency Across Recorded Streams")
        ax.legend(loc="lower right", fontsize=7.8)
    despine(ax)

    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
