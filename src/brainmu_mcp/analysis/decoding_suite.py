from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal
from sklearn.metrics import r2_score

from ..plot_style import PALETTE, apply_pub_style, despine
from ..representations.alignment import left_edge
from ..representations.bundle import bundle_file, has_decoder, has_window_features, read_manifest
from .cohort import Cohort, evaluate_cohort
from .neuro_standard import _anatomical_roi_groups
from .observations import purge_bundle_context
from .preprocessing import EEG_PHYSIOLOGICAL_BANDS, _accepted_samples
from .probe import (
    SIDE_DEFINITION,
    SIDE_LABEL,
    _centered,
    _classification_score,
    _codevec_only,
    _correlation,
    _cv_predict,
    _linear_cka,
    _load_neural_features,
    _varying_coordinates,
)
from .window_cv import WindowCV, make_window_cv, match_target_rows, target_fields


def _classical_bandpower_features(clean_npz_path: Path, window_times_s: np.ndarray) -> np.ndarray:
    """Compute standard 5-band log-power features across anatomical ROIs on the exact same [W, 2] windows."""
    with np.load(clean_npz_path, allow_pickle=False) as z:
        x_uv = np.asarray(z["data"], dtype=np.float64) * 1e6
        fs = float(np.asarray(z["fs"]).reshape(-1)[0])
        ch_names = [str(c) for c in np.asarray(z["channel_names"]).reshape(-1).tolist()]
        good_mask = np.asarray(z["good_channel_mask"], dtype=bool) if "good_channel_mask" in z else np.ones(len(ch_names), dtype=bool)
        regions = z.get("channel_regions")
        accepted = _accepted_samples(z, x_uv, good_mask)
        ts = (np.asarray(z["timestamps_s"], dtype=np.float64) if "timestamps_s" in z else
              float(z.get("t_start_s", 0.)) + np.arange(x_uv.shape[1]) / fs)

    rois = _anatomical_roi_groups(ch_names, good_mask, regions)
    roi_list = list(rois.values())
    n_w = len(window_times_s)
    valid_bands = [(bn, f0, min(f1, 0.45 * fs)) for bn, f0, f1 in EEG_PHYSIOLOGICAL_BANDS if f0 < 0.42 * fs]
    feats = np.zeros((n_w, len(roi_list) * len(valid_bands)), dtype=np.float32)

    if (not np.isfinite(fs) or fs <= 0 or not ts.size or ts.shape != (x_uv.shape[1],)
            or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any()):
        raise ValueError("Bandpower needs increasing finite timestamps_s matching the signal.")
    for w, (a, b) in enumerate(np.searchsorted(ts, left_edge(window_times_s))):
        lo, hi = window_times_s[w]
        if (lo < left_edge(ts[0]) or ts[-1] + 1 / fs < left_edge(hi)
                or (np.diff(ts[a:b]) > 1.5 / fs).any() or a == b
                or ts[a] > lo + 1.5 / fs or hi > ts[b - 1] + 1.5 / fs):
            raise ValueError(f"Bandpower window {w} lacks continuous signal coverage.")
        if not accepted[a:b].all():
            raise ValueError(f"Bandpower window {w} contains missing or rejected samples. "
                             "Use windows fully covered by sample_clean_mask or omit clean_npz_path.")
        seg = x_uv[:, a:b]
        if seg.shape[1] < 16:
            raise ValueError(f"Bandpower window {w} has fewer than 16 samples. Check timestamps and coverage.")
        fq, psd = sp_signal.welch(seg, fs=fs, nperseg=min(seg.shape[1], max(32, int(round(fs)))), axis=-1)
        col = 0
        for r_idx in roi_list:
            r_psd = np.mean(psd[r_idx], axis=0)
            for _, b0, b1 in valid_bands:
                bsel = (fq >= b0) & (fq <= b1)
                bp = float(np.mean(r_psd[bsel])) if bsel.any() else 1e-12
                feats[w, col] = np.log10(max(bp, 1e-12))
                col += 1
    return feats


def _cv_score_continuous(x: np.ndarray, y: np.ndarray, cv: WindowCV) -> tuple[float, float]:
    """Average physical output coordinates rather than fitting PCA on all labels."""
    target = np.asarray(y, dtype=np.float64).reshape(len(y), -1)
    pred = _cv_predict(x, target, cv)
    held = cv.test_rows
    varying = _varying_coordinates(target[held])
    target, pred = target[held][:, varying], pred[held][:, varying]
    scores = [_correlation(a, b) for a, b in zip(target.T, pred.T)]
    return float(np.mean(scores)), float(r2_score(target, pred))


def _descriptive_similarity(
    x_neural: np.ndarray,
    continuous_factors: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare neural features with each factor before and after residualizing it on the others."""
    if len(continuous_factors) < 2 or len(x_neural) < 8:
        return {}

    def _compress_factor(arr: np.ndarray, max_pcs: int = 4) -> np.ndarray:
        ac = _centered(arr.reshape(len(arr), -1), standardize=True)
        if ac.shape[1] > max_pcs:
            u, sv, _ = np.linalg.svd(ac, full_matrices=False)
            k = min(max_pcs, len(sv))
            return u[:, :k] * sv[:k]
        return ac

    names = list(continuous_factors.keys())
    mats = {k: _compress_factor(v, max_pcs=3) for k, v in continuous_factors.items()}
    full_mat = np.concatenate([mats[k] for k in names], axis=1)
    full_cka = _linear_cka(x_neural, full_mat)
    marginal: dict[str, float] = {}
    residual: dict[str, float | None] = {}
    for k in names:
        yk = mats[k]
        marginal[k] = round(_linear_cka(x_neural, yk), 4)
        # A ridge residual can be a scaled copy of an identical factor.
        # CKA cancels that scale. Project exactly and flag zero residuals.
        z_other = np.concatenate([mats[o] for o in names if o != k], axis=1)
        yk_resid = yk - z_other @ np.linalg.lstsq(z_other, yk, rcond=None)[0]
        if np.linalg.norm(yk_resid) <= 1e-8 * np.linalg.norm(yk):
            residual[k] = None
        else:
            residual[k] = round(_linear_cka(x_neural, yk_resid), 4)

    return {
        "metric": "Descriptive linear CKA (marginal and residualized factors)",
        "full_joint_cka": round(full_cka, 4),
        "marginal_cka": marginal,
        "residual_cka": residual,
        "unidentifiable_factors": [k for k, value in residual.items() if value is None],
    }


def run_multivariable_decoding(
    bundle_dir: str | Path,
    targets_npz_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    cohort: Cohort | dict | None = None,
    clean_npz_path: str | Path | None = None,
    n_shifts: int | None = None,
) -> dict[str, Any]:
    """Decode multiple discrete/continuous behavioral & experimental variables and benchmark brainµ vs classical bandpower.

    Use cohort for classification directly on a v1 dataset with optional per-session raw signals.
    For an individual NeuralBundle, supply targets_npz_path with these fields.
      - target_meta_json: JSON dict mapping target_key -> {'label': str, 'kind': 'classification' | 'regression'}
      - <target_key>: array [W] or [W, D_k] aligned to the W windows of bundle_dir
      - window_times_s [W, 2] on a physical clock or matching trial_id [W]
      - optional groups [W] or fold [W] for CV and recording_ids [W] for independent clocks
    """
    if output_dir is None:
        raise ValueError("Specify output_dir.")
    if cohort is not None:
        if targets_npz_path is not None or n_shifts is not None:
            raise ValueError("Cohort labels and controls come from the dataset. Omit targets_npz_path and n_shifts.")
        return evaluate_cohort(bundle_dir, cohort, output_dir, clean_npz_path)
    if targets_npz_path is None:
        raise ValueError("Supply targets_npz_path for a NeuralBundle or cohort for a v1 dataset.")
    n_shifts = 100 if n_shifts is None else n_shifts
    bdir = Path(bundle_dir).expanduser().resolve()
    tpath = Path(targets_npz_path).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(bdir)
    with np.load(bundle_file(bdir, manifest, "tokens_and_side.npz"), allow_pickle=False) as tz:
        win_times = tz["window_times_s"]
    n_w = len(win_times)

    with np.load(tpath, allow_pickle=False) as z:
        t_meta = target_fields(z)
        labels = [str(v.get("label", k)) for k, v in t_meta.items()]
        if len(labels) != len(set(labels)):
            raise ValueError("Use distinct target labels in target_meta_json to distinguish factors.")
        alignment = match_target_rows(bdir, manifest, win_times, z)
        cv = make_window_cv(win_times, z.get("groups"), z.get("recording_ids"), fold=z.get("fold"))
        purge_bundle_context(bdir, manifest, cv)
        cv.summary["target_alignment"] = alignment
        if manifest.get("clock_source") == "trial_order":
            if clean_npz_path is not None:
                raise ValueError("Bandpower alignment requires a physical window clock.")
            cv.summary.update(shift_scope="within trial order (no physical clock)",
                              median_stride_s=None)
        targets_data = {k: np.asarray(z[k]) for k in t_meta}

    feature_tiers: dict[str, np.ndarray] = {}
    if clean_npz_path is not None:
        if len(cv.records) > 1:
            raise ValueError("Classical bandpower requires one continuous recording per clean_npz_path.")
        feature_tiers["Classical Bandpower"] = _classical_bandpower_features(Path(clean_npz_path), win_times)
    tiers = {"codevec": "brainµ Codebook Vectors (64d)"}
    if not _codevec_only(manifest):
        if has_window_features(bdir, manifest, "encoder"):
            tiers["encoder_features"] = "brainµ Encoder (1024d)"
        tiers["prequant"] = "brainµ Prequant (64d)"
        has_side = "fmri" not in manifest.get("entry", "")
        if has_side:
            tiers["prequant_and_side"] = f"brainµ Prequant + {SIDE_LABEL}"
        if has_decoder(bdir, manifest):
            tiers["decoder_features"] = "brainµ Decoder (1024d)"
            if has_side:
                tiers["decoder_and_side"] = f"brainµ Decoder + {SIDE_LABEL}"
    for tier, label in tiers.items():
        feature_tiers[label], _, _ = _load_neural_features(bdir, tier, for_cv=True)
    primary = next(reversed(tiers))
    primary_tier_name = tiers[primary]
    x_primary = feature_tiers[primary_tier_name]

    per_target_results: dict[str, Any] = {}
    continuous_factors: dict[str, np.ndarray] = {}

    for t_key, info in t_meta.items():
        y = targets_data[t_key]
        lbl = str(info.get("label", t_key))
        kind = info.get("kind", "regression")
        if y.ndim not in (1, 2) or len(y) != n_w or not y.size:
            raise ValueError(f"{t_key} must have {n_w} aligned rows, got shape {y.shape}.")
        if y.dtype.kind in "fc" and not np.isfinite(y).all():
            raise ValueError(f"Non-finite values in {t_key}.")
        extra = {}
        if kind == "classification":
            if y.ndim != 1 or len(np.unique(y)) < 2:
                raise ValueError(f"{t_key} must have shape [W] and at least two classes.")
            metric = "Balanced Accuracy"
            scores = {label: _classification_score(x, y, cv) for label, x in feature_tiers.items()}
            nulls = [_classification_score(x_primary, y[order], cv) for order in cv.shifts(n_shifts)]
            extra["folds_missing_training_classes"] = [
                i for i, (tr, _) in enumerate(cv.splits, 1) if len(np.unique(y[tr])) < len(np.unique(y))
            ]
        elif kind == "regression":
            continuous_factors[lbl] = y
            metric = "Cross-Validated Pearson r"
            if y.ndim == 2 and y.shape[1] > 1:
                metric += " (mean over varying coordinates)"
            fits = {label: _cv_score_continuous(x, y, cv) for label, x in feature_tiers.items()}
            scores = {label: fit[0] for label, fit in fits.items()}
            extra["cv_r2"] = round(fits[primary_tier_name][1], 4)
            nulls = [_cv_score_continuous(x_primary, y[order], cv)[0] for order in cv.shifts(n_shifts)]
        else:
            raise ValueError(f"Unknown target kind for {t_key}: {kind}.")
        obs = scores[primary_tier_name]
        cv.summary["n_shifts"] = len(nulls)
        per_target_results[t_key] = {
            "label": lbl,
            "kind": kind,
            "metric_name": metric,
            "primary_tier": primary,
            "primary_score": round(obs, 4),
            "chance_or_null_mean": round(float(np.mean(nulls)), 4),
            "null_95th": round(float(np.percentile(nulls, 95)), 4),
            "p_value": round((int(np.sum(np.asarray(nulls) >= obs)) + 1) / (len(nulls) + 1), 4),
            "feature_ladder": {label: round(value, 4) for label, value in scores.items()},
            **extra,
        }

    similarity = {}
    if len(continuous_factors) >= 2:
        descriptive = x_primary
        if primary != "codevec":
            descriptive, _, _ = _load_neural_features(bdir, primary)
        similarity = _descriptive_similarity(descriptive, continuous_factors)
    fig_path = out_p / "multivariable_decoding.png"
    _render_multivar_figure(fig_path, per_target_results, list(feature_tiers.keys()), primary_tier_name, similarity)

    definitions = {
        "brainmu_codevec_64d": "Mean of the 64-dimensional codebook vectors in each window.",
    }
    if "prequant" in tiers:
        definitions["brainmu_prequant_64d"] = "Mean projection before quantization."
    if "prequant_and_side" in tiers:
        definitions["side_info"] = SIDE_DEFINITION
    if "encoder_features" in tiers:
        definitions["brainmu_encoder_1024d"] = "Mean final encoder state before the quantization projection."
    if "decoder_features" in tiers:
        definitions["brainmu_decoder_1024d"] = "Mean final decoder state."
    if similarity:
        definitions["residual_cka"] = (
            "Descriptive similarity on all windows after linear projection on the remaining factors. "
            "High dimensions can inflate CKA. Null if no independent variation remains."
        )
    report = {
        "status": "ok",
        "n_windows": n_w,
        "primary_representation": primary_tier_name,
        "primary_tier": primary,
        "feature_tiers": tiers,
        "cross_validation": cv.summary,
        "analysis_context": {
            "scope_and_purpose": (
                "Tests which target variables can be predicted from the available representations "
                "using the same cross-validation splits."
            ),
            "concept_definitions": definitions,
            "communication_rule": (
                "The last available feature tier is primary. Circular shifts, unadjusted p-values and R² refer "
                "only to that tier. Compare levels across runs using the same primary_tier."
            ),
        },
        "targets": per_target_results,
        "descriptive_similarity": similarity,
        "figure_path": str(fig_path),
    }
    report["report_path"] = str(out_p / "multivariable_decoding_report.json")
    (out_p / "multivariable_decoding_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _render_multivar_figure(
    fig_path: Path,
    per_target: dict[str, Any],
    tier_names: list[str],
    primary_tier: str,
    similarity: dict[str, Any],
) -> None:
    apply_pub_style()
    n_cols = 3 if similarity else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5.4 * n_cols, 4.8), dpi=160)
    if n_cols == 2:
        ax0, ax1 = axes
        ax2 = None
    else:
        ax0, ax1, ax2 = axes

    t_keys = list(per_target.keys())
    t_labels = [per_target[k]["label"] for k in t_keys]
    obs_vals = [per_target[k]["primary_score"] for k in t_keys]
    null_vals = [per_target[k]["chance_or_null_mean"] for k in t_keys]

    yp = np.arange(len(t_keys))
    h = 0.36
    ax0.barh(yp + h / 2, obs_vals, height=h, color=PALETTE["navy"], label=f"Observed ({primary_tier})", alpha=0.92)
    ax0.barh(yp - h / 2, null_vals, height=h, color=PALETTE["light_gray"], edgecolor=PALETTE["slate"], label="Time-Shift Drift Baseline")
    ax0.axvline(0.0, color="#334155", lw=0.8)
    ax0.set_yticks(yp)
    ax0.set_yticklabels(t_labels)
    ax0.invert_yaxis()
    x_lo = min(-0.05, min(obs_vals + null_vals) - 0.08)
    x_hi = max(obs_vals + null_vals) + 0.16
    ax0.set_xlim(x_lo, x_hi)
    ax0.set_xlabel("Cross-Validated Score (BalAcc or Pearson r)")
    ax0.set_title("A. Multi-Variable Neural Decoding")
    ax0.legend(loc="upper right", fontsize=7.6)
    despine(ax0)

    # Panel B: Feature Ladder comparison (Classical Bandpower vs brainµ tiers)
    xp = np.arange(len(t_keys))
    w = 0.8 / len(tier_names)
    t_cols = [PALETTE[k] for k in ("slate", "blue", "purple", "teal", "vermilion", "amber", "navy")]
    for ti, tn in enumerate(tier_names):
        vals = [per_target[k]["feature_ladder"][tn] for k in t_keys]
        off = (ti - (len(tier_names) - 1) / 2.0) * w
        ax1.bar(xp + off, vals, width=w * 0.92, color=t_cols[ti % len(t_cols)], label=tn, alpha=0.9)
    ax1.axhline(0.0, color="#334155", lw=0.8)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(t_labels, rotation=22, ha="right")
    ax1.set_ylabel("Cross-Validated Decoding Score")
    ax1.set_title("B. Decoding by Representation")
    ax1.legend(loc="best", fontsize=7.5)
    despine(ax1)

    if ax2 is not None and similarity:
        marg = similarity["marginal_cka"]
        uniq = similarity["residual_cka"]
        f_lbls = list(marg.keys())
        xf = np.arange(len(f_lbls))
        wf = 0.36
        ax2.bar(xf - wf / 2, [marg[k] for k in f_lbls], width=wf, color=PALETTE["blue"], label="Marginal CKA", alpha=0.88)
        bars = [np.nan if uniq[k] is None else uniq[k] for k in f_lbls]
        ax2.bar(xf + wf / 2, bars, width=wf, color=PALETTE["vermilion"], label="Residual CKA", alpha=0.9)
        for i, key in enumerate(f_lbls):
            if uniq[key] is None:
                ax2.text(i + wf / 2, 0, "N/A", ha="center", va="bottom", fontsize=7)
        ax2.set_xticks(xf)
        ax2.set_xticklabels(f_lbls, rotation=22, ha="right")
        ax2.set_ylabel("Linear CKA (0–1)")
        ax2.set_title("C. Marginal and Residual Associations")
        ax2.legend(loc="best", fontsize=7.8)
        despine(ax2)

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
