from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from ..plot_style import PALETTE, apply_pub_style, despine
from ..representations.alignment import pool_samples
from ..representations.bundle import bundle_file, has_decoder, read_manifest, window_side_summary
from .observations import purge_bundle_context
from .window_cv import WindowCV, make_window_cv, match_target_rows

SIDE_LABEL = "Window mean + log scale"
SIDE_DEFINITION = "Means and log1p(abs(window_scale)) across the full encoding window, by slot and row."
TIER_FRIENDLY_LABELS = {
    "encoder_features": "Encoder (1024)",
    "prequant": "Prequant (64)",
    "codevec": "Codebook (64)",
    "decoder_features": "Decoder (1024)",
    "side_only": SIDE_LABEL,
    "prequant_and_side": f"Prequant + {SIDE_LABEL}",
    "decoder_and_side": f"Decoder + {SIDE_LABEL}",
}


def _codevec_only(manifest: dict[str, Any]) -> bool:
    return manifest.get("bundle_type") == "brainrosetta_tokens_v1"


def _centered(x: np.ndarray, *, standardize: bool = False) -> np.ndarray:
    """Center descriptive features in float64. A constant column stays exactly zero in any units."""
    a = x.astype(np.float64)
    a -= a[0]
    a -= a.mean(axis=0)
    if standardize:
        scale = a.std(axis=0)
        np.divide(a, scale, out=a, where=scale > 0)
    return a


def _default_feature_tier(bundle_dir: Path, *, prefer_decoder: bool = False) -> str:
    manifest = read_manifest(bundle_dir)
    if _codevec_only(manifest):
        return "codevec"
    if "fmri" in manifest.get("entry", ""):
        return "decoder_features" if prefer_decoder and has_decoder(bundle_dir, manifest) else "prequant"
    if prefer_decoder and has_decoder(bundle_dir, manifest):
        return "decoder_and_side"
    return "prequant_and_side"


def _load_neural_features(
    bundle_dir: Path, tier: str, *, for_cv: bool = False
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    manifest = read_manifest(bundle_dir)
    if _codevec_only(manifest) and tier != "codevec":
        raise ValueError(f"This probe supports 'codevec' for BrainRosetta imports. Requested '{tier}'.")
    if tier not in TIER_FRIENDLY_LABELS:
        raise ValueError(f"Unknown feature tier {tier}.")
    side = None
    with np.load(bundle_file(bundle_dir, manifest, "tokens_and_side.npz"), allow_pickle=False) as tz:
        win_times = tz["window_times_s"]
        if tier == "side_only" or tier.endswith("_and_side"):
            if "n_rows" in manifest or "row_labels" in manifest or "fmri" in manifest.get("entry", ""):
                side = window_side_summary(tz, manifest)
            else:
                # Early bundles predate row metadata and valid-row masks.
                if "window_side_summary" not in tz:
                    raise ValueError(f"Feature tier '{tier}' requires window_side_summary in tokens_and_side.npz.")
                side = tz["window_side_summary"]
            if "window_row_valid" in tz:
                valid = tz["window_row_valid"].reshape(len(side), -1)
                side = np.where(np.tile(valid, (1, 2)), side, np.nan)
    if len(win_times) != manifest.get("n_windows", len(win_times)):
        raise ValueError("Window count differs from manifest.n_windows.")

    def checked(values: np.ndarray, *, masked: bool = False) -> np.ndarray:
        if values.ndim != 2 or len(values) != len(win_times):
            raise ValueError(f"Inconsistent window feature shape {values.shape} for {tier}.")
        if np.isinf(values).any() or (not masked and np.isnan(values).any()):
            raise ValueError(f"Non-finite window feature for {tier}.")
        values = values.astype(np.float32)
        if not for_cv and np.isnan(values).any():
            # Descriptive plots use the observed column mean. Predictive fits
            # retain missing values until the training rows are known.
            means = np.nansum(values, axis=0) / np.maximum(1, np.isfinite(values).sum(axis=0))
            values = np.where(np.isnan(values), means, values)
        return values

    def normalized(x: np.ndarray) -> np.ndarray:
        x = _centered(x)
        scale = np.linalg.norm(x, axis=1).mean()
        return x / scale if scale else x

    # Whole-record centering/SVD is only for descriptive geometry. Predictive
    # fits receive the original columns and fit transforms on training rows.
    if side is not None:
        side = checked(side, masked=True)
        if not for_cv and side.shape[1] > 32 and len(side) >= 4:
            u, sv, _ = np.linalg.svd(_centered(side), full_matrices=False)
            side = u[:, :16] * sv[:16]
        if tier == "side_only":
            return side, win_times, manifest
    name = "window_" + tier.removesuffix("_and_side").removesuffix("_features") + "_mean.npy"
    x = np.load(bundle_file(bundle_dir, manifest, name), allow_pickle=False)
    if _codevec_only(manifest) and (x.shape != (len(win_times), 64) or not np.isfinite(x).all()):
        raise ValueError("Expected finite BrainRosetta codevec means with shape [W, 64].")
    x = checked(x)
    if side is not None:
        x = np.hstack((x, side)) if for_cv else np.hstack((normalized(x), 0.5 * normalized(side)))
    return x, win_times, manifest


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered linear CKA similarity in [0, 1] between [W, Dx] and [W, Dy]."""
    if len(x) < 3:
        return 0.0
    xc, yc = _centered(x), _centered(y)
    if len(x) < max(x.shape[1], y.shape[1]):
        # Equivalent sample-space form avoids D x D products for short videos.
        kx, ky = xc @ xc.T, yc @ yc.T
        num = np.sum(kx * ky)
        den = np.linalg.norm(kx) * np.linalg.norm(ky)
    else:
        num = np.sum((xc.T @ yc) ** 2)
        den = np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc)
    return float(num / den) if den else 0.0


def _cv_predict(
    x: np.ndarray, y: np.ndarray, cv: WindowCV, *, classification: bool = False, probe: bool = False
) -> np.ndarray:
    """One prediction per held-out row, also for one-column regression."""
    preds = np.zeros_like(y) if classification else np.full(y.shape, np.nan)
    for train, test in cv.splits:
        usable = np.isfinite(x[train]).any(axis=0)
        if not usable.any():
            raise ValueError("No observed features in a training fold.")
        x_train, x_test = x[train][:, usable], x[test][:, usable]
        scaler = StandardScaler().fit(x_train)
        # The standardized training mean is zero, including for masked rows.
        x_train, x_test = (np.nan_to_num(scaler.transform(v), nan=0.0) for v in (x_train, x_test))
        if classification:
            if len(np.unique(y[train])) == 1:
                preds[test] = y[train[0]]
                continue
            model = LogisticRegression(max_iter=500, class_weight="balanced")
        else:
            if not probe and x_train.shape[1] > 24 and len(train) < 80:
                u, sv, vt = np.linalg.svd(x_train, full_matrices=False)
                k = min(16, len(sv), max(2, len(train) - 2))
                x_train = u[:, :k] * sv[:k]
                x_test = x_test @ vt[:k].T
            model = RidgeCV(alphas=np.logspace(-2, 4, 13) if probe else np.logspace(-1, 4, 15))
        model.fit(x_train, y[train])
        preds[test] = model.predict(x_test).reshape(preds[test].shape)
    return preds


def _classification_score(x: np.ndarray, y: np.ndarray, cv: WindowCV) -> float:
    held = cv.test_rows
    if len(np.unique(y[held])) != len(np.unique(y)):
        raise ValueError("Balanced accuracy needs every class in the combined test set.")
    preds = _cv_predict(x, y, cv, classification=True)
    return float(balanced_accuracy_score(y[held], preds[held]))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else 0.0


def _varying_coordinates(y: np.ndarray) -> np.ndarray:
    varying = np.any(y != y[0], axis=0)
    if not varying.any():
        raise ValueError("Regression requires at least one varying target coordinate.")
    return varying


def _block_cv_ridge_cosine(x: np.ndarray, y: np.ndarray, cv: WindowCV) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
    held = cv.test_rows
    varying = _varying_coordinates(y[held])
    pred = _cv_predict(x, y, cv, probe=True)
    r2 = float(r2_score(y[held][:, varying], pred[held][:, varying]))
    if y.shape[1] == 1:
        return _correlation(y[held, 0], pred[held, 0]), r2
    # Retain all target coordinates. The reference point for cosine must not
    # depend on held-out targets, including for high-dimensional visual data.
    cos = np.empty(len(y))
    for train, test in cv.splits:
        center = y[train].mean(axis=0)
        a, b = pred[test] - center, y[test] - center
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cos[test] = np.divide((a * b).sum(axis=1), norm, out=np.zeros_like(norm), where=norm > 0)
    return float(cos[held].mean()), r2


def _lag_profile(x: np.ndarray, y: np.ndarray, cv: WindowCV, max_steps: int) -> tuple[dict, list]:
    scores, pairs = {}, []
    centers = cv.times.mean(axis=1)
    limit = min(max_steps, len(x) // 4)
    for step in range(-limit, limit + 1):
        left, right = cv.lag_pairs(step)
        if len(left) < 4:
            continue
        delay = centers[right] - centers[left]
        median = float(np.median(delay))
        score = round(_linear_cka(x[left], y[right]), 4)
        scores[f"{median:+.2f}s (step {step:+d})"] = score
        pairs.append({"step": step, "pairs": len(left), "median_s": median,
                      "min_s": float(delay.min()), "max_s": float(delay.max()), "cka": score})
    return scores, pairs


def analyze_neural_probe(
    bundle_dir: str | Path,
    target_source: str | Path,
    *,
    feature_tier: str = "auto",
    task_type: str = "auto",
    max_lag_steps: int = 3,
    n_permutations: int = 200,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Probe decodable information or cross-modal temporal alignment in a NeuralBundle with circular-shift controls."""
    if task_type not in ("auto", "classification", "regression"):
        raise ValueError("task_type must be auto, classification or regression.")
    bdir = Path(bundle_dir).expanduser().resolve()
    tpath = Path(target_source).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else bdir
    out_dir.mkdir(parents=True, exist_ok=True)

    if feature_tier == "auto":
        feature_tier = _default_feature_tier(bdir)
    x_feat, x_times, x_manifest = _load_neural_features(bdir, feature_tier)
    n_w = len(x_feat)
    if n_w < 4:
        return {
            "status": "error",
            "errors": [
                f"NeuralBundle only has {n_w} windows (< 4). Re-run encode_neural with shorter window_s (e.g., window_s=1.0, stride_s=1.0) to get enough non-overlapping temporal windows for statistical probing."
            ],
        }

    groups = recording_ids = fold = y_man = None
    alignment = "pooled"
    target_desc = ""
    is_classification = False

    if tpath.is_dir() and (tpath / "visual_manifest.json").is_file():
        vman = json.loads((tpath / "visual_manifest.json").read_text(encoding="utf-8"))
        if x_manifest.get("clock_source") == "trial_order":
            raise ValueError("Video alignment requires physical window_times_s on the neural recording.")
        f_emb = np.load(tpath / "frame_embeddings.npy")
        f_ts = np.load(tpath / "frame_timestamps_s.npy")
        y_target, counts = pool_samples(f_emb, f_ts, x_times)
        if not counts.all():
            raise ValueError("Some neural windows have no visual frames. Check clock origin and coverage.")
        target_desc = f"SigLIP2 visual stream ({vman['siglip_variant']}, {y_target.shape[1]}d)"
    elif tpath.is_dir() and (tpath / "manifest.json").is_file():
        target_tier = _default_feature_tier(tpath).removesuffix("_and_side")
        y_raw, y_times, y_man = _load_neural_features(tpath, target_tier, for_cv=True)
        if "trial_order" in (x_manifest.get("clock_source"), y_man.get("clock_source")):
            with np.load(bundle_file(bdir, x_manifest, "tokens_and_side.npz")) as left, np.load(
                bundle_file(tpath, y_man, "tokens_and_side.npz")
            ) as right:
                if ("window_trial_id" not in left or "window_trial_id" not in right
                        or not np.array_equal(left["window_trial_id"].astype(str), right["window_trial_id"].astype(str))):
                    raise ValueError("Trial-order bundles require matching trial IDs. Supply physical times to pool.")
            alignment = "trial_id"
            y_target = y_raw
        elif y_times.shape == x_times.shape and np.allclose(y_times, x_times, atol=1e-6, rtol=0):
            y_target = y_raw
            alignment = "timestamps"
        else:
            y_target, counts = pool_samples(y_raw, y_times.mean(axis=1), x_times)
            if not counts.all():
                raise ValueError("Some neural windows have no paired samples. Check clock origin and coverage.")
        target_desc = f"Paired brainµ bundle ({target_tier}, {y_man['entry']}, {y_target.shape[1]}d)"
    elif tpath.is_file() and tpath.suffix.lower() == ".npz":
        with np.load(tpath, allow_pickle=False) as z:
            alignment = match_target_rows(bdir, x_manifest, x_times, z)
            groups, recording_ids, fold = z.get("groups"), z.get("recording_ids"), z.get("fold")
            if "labels" in z and task_type in ("auto", "classification"):
                y_target = np.asarray(z["labels"])
                is_classification = True
                target_desc = f"Discrete labels ({len(np.unique(y_target))} classes)"
            elif task_type == "classification":
                raise ValueError("Classification requires an NPZ with labels [W].")
            elif "targets" in z:
                y_target = np.asarray(z["targets"], dtype=np.float32)
                if y_target.ndim == 1:
                    y_target = y_target[:, None]
                target_desc = f"Continuous targets (shape {y_target.shape})"
            elif task_type == "regression":
                raise ValueError("Regression requires targets [W] or [W, K].")
            else:
                return {"status": "error", "errors": [f"Target .npz {tpath} must contain 'labels' or 'targets'."]}
        if not y_target.ndim or len(y_target) != n_w:
            raise ValueError(f"Expected {n_w} aligned target rows, got shape {y_target.shape}.")
    else:
        return {"status": "error", "errors": [f"Unrecognized target_source: {tpath}"]}

    if task_type == "classification" and not is_classification:
        raise ValueError("Classification requires an NPZ with labels [W].")
    if max_lag_steps < 0:
        raise ValueError("max_lag_steps must be non-negative.")
    if is_classification and y_target.ndim != 1:
        raise ValueError("labels must have shape [W].")
    if not is_classification and (y_target.ndim != 2 or not y_target.shape[1]):
        raise ValueError("targets must have shape [W] or [W, K].")
    if y_target.dtype.kind in "fc" and not np.isfinite(y_target).all():
        raise ValueError("Targets contain missing or non-finite values.")
    cv = make_window_cv(x_times, groups, recording_ids, fold=fold)
    purge_bundle_context(bdir, x_manifest, cv)
    if y_man is not None:
        purge_bundle_context(tpath, y_man, cv, pooled=alignment == "pooled")
    cv.summary["target_alignment"] = alignment
    if x_manifest.get("clock_source") == "trial_order":
        cv.summary.update(shift_scope="within trial order (no physical clock)",
                          median_stride_s=None)
    x_cv = x_feat
    if feature_tier == "side_only" or feature_tier.endswith("_and_side"):
        x_cv, _, _ = _load_neural_features(bdir, feature_tier, for_cv=True)
    fig_path = out_dir / "probe_analysis.png"

    if is_classification:
        classes, counts = np.unique(y_target, return_counts=True)
        if len(classes) < 2 or counts.min() < 2:
            return {"status": "error", "errors": ["Classification requires at least two classes and two rows per class."]}
        obs_score = _classification_score(x_cv, y_target, cv)
        null_scores = [_classification_score(x_cv, y_target[order], cv) for order in cv.shifts(n_permutations)]
        cv.summary["n_shifts"] = len(null_scores)
        cv.summary["folds_missing_training_classes"] = [
            i for i, (tr, _) in enumerate(cv.splits, 1) if len(np.unique(y_target[tr])) < len(classes)
        ]
        null_arr = np.asarray(null_scores)
        pval = float((np.sum(null_arr >= obs_score) + 1) / (len(null_arr) + 1))

        apply_pub_style()
        fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.4), dpi=150)
        ax.hist(null_arr, bins=min(20, max(5, len(null_arr) // 3)), color=PALETTE["light_gray"], edgecolor=PALETTE["slate"], label="Circular Shift Null")
        ax.axvline(obs_score, color=PALETTE["vermilion"], lw=2.3, label=f"Observed Accuracy = {obs_score*100:.1f}% (p={pval:.3f})")
        ax.axvline(1.0 / len(classes), color=PALETTE["blue"], ls="--", lw=1.3, label=f"Theoretical Chance = {100.0/len(classes):.1f}%")
        ax.set_title(f"Label Decoding from brainµ Features ({x_manifest['entry']}, n={cv.summary['n_test']} test windows)")
        ax.set_xlabel("Cross-Validated Balanced Accuracy")
        ax.set_ylabel("Control Count")
        ax.legend(fontsize=8)
        despine(ax)
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

        report = {
            "status": "ok",
            "mode": "classification_probe",
            "cross_validation": cv.summary,
            "neural_entry": x_manifest["entry"],
            "feature_tier": feature_tier,
            "feature_label": TIER_FRIENDLY_LABELS[feature_tier],
            "target": target_desc,
            "n_windows": n_w,
            "scientific_explanation": {
                "what_and_why": (
                    f"Tested whether brainµ neural representations distinguish the experimental task conditions ({target_desc}) "
                    "above chance and above slow temporal-drift controls."
                ),
                "how_computed": (
                    f"Evaluated L2 logistic regression on {cv.summary['n_test']} held-out windows "
                    f"using {cv.summary['scheme']} splits with overlapping training intervals removed. "
                    f"Circular controls shift labels {cv.summary['shift_scope']}."
                ),
                "key_finding_and_caveat": (
                    f"Balanced accuracy = {obs_score*100:.1f}% vs chance {100.0/len(classes):.1f}% "
                    f"(time-shift null mean = {float(null_arr.mean())*100:.1f}%, p = {pval:.3f}). "
                    + (" Some training folds lack classes." if cv.summary["folds_missing_training_classes"] else "")
                ),
            },
            "balanced_accuracy": round(obs_score, 4),
            "chance_level": round(1.0 / len(classes), 4),
            "null_mean": round(float(null_arr.mean()), 4),
            "null_95th": round(float(np.percentile(null_arr, 95)), 4),
            "p_value": round(pval, 4),
            "figure_path": str(fig_path),
        }
        report["report_path"] = str(out_dir / "probe_report.json")
        (out_dir / "probe_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    # Continuous / Multimodal alignment & regression probe
    obs_cka = _linear_cka(x_feat, y_target)
    obs_cv_align, obs_r2 = _block_cv_ridge_cosine(x_cv, y_target, cv)
    null_cka, null_cv = [], []
    for order in cv.shifts(n_permutations):
        y_sh = y_target[order]
        null_cka.append(_linear_cka(x_feat, y_sh))
        null_cv.append(_block_cv_ridge_cosine(x_cv, y_sh, cv)[0])
    cv.summary["n_shifts"] = len(null_cka)
    null_cka_arr = np.asarray(null_cka)
    p_cka = float((np.sum(null_cka_arr >= obs_cka) + 1) / (len(null_cka_arr) + 1))

    if x_manifest.get("clock_source") == "trial_order":
        lag_cka, lag_details = {}, []
    else:
        lag_cka, lag_details = _lag_profile(x_feat, y_target, cv, max_lag_steps)
    win_dt = cv.summary["median_window_s"]

    tier_comparison: dict[str, float] = {}
    candidates = ("codevec",) if _codevec_only(x_manifest) else TIER_FRIENDLY_LABELS
    for cand_tier in candidates:
        if "fmri" in x_manifest.get("entry", "") and "side" in cand_tier:
            continue
        if cand_tier == feature_tier:
            tier_comparison[cand_tier] = round(obs_cka, 4)
            continue
        try:
            xt, _, _ = _load_neural_features(bdir, cand_tier)
            tier_comparison[cand_tier] = round(_linear_cka(xt, y_target), 4)
        except FileNotFoundError:
            continue

    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)
    fig.suptitle(f"Stage 4 · Neural ↔ Multimodal Temporal Coupling ({x_manifest['entry']} vs {target_desc})", fontsize=11, fontweight="bold")

    axes[0].hist(null_cka_arr, bins=min(18, max(5, len(null_cka_arr) // 2)), color=PALETTE["light_gray"], edgecolor=PALETTE["slate"], label="Circular shifts")
    axes[0].axvline(obs_cka, color=PALETTE["vermilion"], lw=2.3, label=f"True Time-Aligned = {obs_cka:.3f} (p={p_cka:.3f})")
    axes[0].set_title("A. Co-variation vs Circular Shifts")
    axes[0].set_xlabel("Trajectory Co-variation Index (0–1)")
    axes[0].set_ylabel("Shifted Control Count")
    axes[0].legend(fontsize=8)
    despine(axes[0])

    if lag_cka:
        lag_x = [p["median_s"] for p in lag_details]
        lag_y = [p["cka"] for p in lag_details]
        axes[1].plot(lag_x, lag_y, marker="o", ms=5.5, color=PALETTE["navy"], lw=1.8)
        axes[1].axvline(0.0, color=PALETTE["slate"], ls="--", lw=1.0, label="Simultaneous (0 s)")
        axes[1].set_xlabel("Median center lag (s), positive if brain leads")
        axes[1].set_ylabel("Trajectory Co-variation Index")
        axes[1].set_title("B. Lead / Lag Timing Relationship")
        axes[1].legend(loc="best")
    else:
        axes[1].set_axis_off()
        axes[1].text(0.5, 0.5, "No physical lag estimates", ha="center", transform=axes[1].transAxes)
    despine(axes[1])

    if tier_comparison:
        t_names = list(tier_comparison.keys())
        t_disp = [TIER_FRIENDLY_LABELS.get(k, k) for k in t_names]
        t_vals = [tier_comparison[k] for k in t_names]
        colors = [PALETTE[k] for k in ("blue", "purple", "amber", "teal", "vermilion", "slate")]
        axes[2].bar(t_disp, t_vals, width=0.62, color=colors, alpha=0.9)
        plt.setp(axes[2].get_xticklabels(), rotation=30, ha="right", fontsize=8)
        axes[2].set_ylabel("Trajectory Co-variation Index")
        axes[2].set_title("C. Alignment by Representation")
    despine(axes[2])

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_path)
    plt.close(fig)

    timing = ("Lags use the median difference between paired window centers within a recording."
              if lag_cka else "No physical lags were estimated.")
    report = {
        "status": "ok",
        "mode": "continuous_alignment_and_probe",
        "neural_entry": x_manifest["entry"],
        "feature_tier": feature_tier,
        "feature_label": TIER_FRIENDLY_LABELS[feature_tier],
        "target": target_desc,
        "n_windows": n_w,
        "window_duration_s": round(win_dt, 3),
        "cross_validation": cv.summary,
        "temporal_lag_details": lag_details,
        "scientific_explanation": {
            "what_and_why": (
                f"Measured how {feature_tier} features co-vary with {target_desc} across the recording."
            ),
            "how_computed": (
                f"1) Computed multivariate trajectory co-variation (centered Linear CKA, 0=orthogonal to 1=identical temporal geometry) "
                f"across {n_w} windows of median duration {win_dt:g} s. "
                f"{timing} "
                f"Ridge regression uses {cv.summary['scheme']} folds with overlapping training intervals removed. "
                f"Predictive scores use {cv.summary['n_test']} held-out windows."
            ),
            "key_finding_and_caveat": (
                f"Observed CKA = {obs_cka:.3f}, mean CKA after shifts {cv.summary['shift_scope']} = "
                f"{null_cka_arr.mean():.3f} (p = {p_cka:.3f}). "
                + ("Overlapping windows share samples." if cv.summary["overlapping_windows"] else "")
            ),
        },
        "alignment_metrics": {
            "linear_cka": round(obs_cka, 4),
            "circular_shift_null_cka_mean": round(float(null_cka_arr.mean()), 4),
            "circular_shift_null_cka_95th": round(float(np.percentile(null_cka_arr, 95)), 4),
            "cka_p_value_vs_circular_shift": round(p_cka, 4),
            "block_cv_ridge_alignment": round(obs_cv_align, 4),
            "block_cv_ridge_r2": round(obs_r2, 4),
            "block_cv_ridge_metric": "Pearson r" if y_target.shape[1] == 1 else "mean cosine",
            "circular_shift_null_cv_mean": round(float(np.mean(null_cv)), 4) if null_cv else None,
        },
        "temporal_lag_cka": lag_cka,
        "representation_tier_comparison_cka": tier_comparison,
        "figure_path": str(fig_path),
    }
    report["report_path"] = str(out_dir / "probe_report.json")
    (out_dir / "probe_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
