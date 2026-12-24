from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

from ..plot_style import PALETTE, apply_pub_style, despine, draw_stage_spans

EEG_PHYSIOLOGICAL_BANDS: list[tuple[str, float, float]] = [
    ("Delta", 0.5, 4.0),
    ("Theta", 4.0, 8.0),
    ("Alpha/Mu", 8.0, 13.0),
    ("Beta", 13.0, 30.0),
    ("Low-Gamma", 30.0, 45.0),
]


def _robust_mad_z(vals: np.ndarray) -> np.ndarray:
    med = float(np.nanmedian(vals))
    mad = float(np.nanmedian(np.abs(vals - med))) * 1.4826
    if mad < 1e-15:
        std = float(np.nanstd(vals))
        mad = std if std > 1e-15 else 1.0
    return (vals - med) / mad


def _line_noise_snr_db(freqs: np.ndarray, psd_mean: np.ndarray, target_hz: float) -> float:
    if freqs[-1] < target_hz + 3.0:
        return 0.0
    peak_sel = (freqs >= target_hz - 1.0) & (freqs <= target_hz + 1.0)
    flank_sel = ((freqs >= target_hz - 5.0) & (freqs < target_hz - 2.0)) | (
        (freqs > target_hz + 2.0) & (freqs <= target_hz + 5.0)
    )
    if not peak_sel.any() or not flank_sel.any():
        return 0.0
    p_peak = float(np.max(psd_mean[peak_sel]))
    p_flank = float(np.median(psd_mean[flank_sel]))
    if p_flank <= 0 or p_peak <= 0:
        return 0.0
    return float(10.0 * np.log10(p_peak / p_flank))


def _filterable_runs(valid: np.ndarray) -> list[slice]:
    """Keep contiguous runs long enough for a fourth-order bandpass, marking shorter runs invalid."""
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    runs = []
    # scipy.signal.sosfiltfilt requires more samples than 3 * (2 * 4 sections + 1).
    for start, stop in edges.reshape(-1, 2):
        if stop - start <= 27:
            valid[start:stop] = False
        else:
            runs.append(slice(start, stop))
    return runs


def _accepted_samples(z, data, good_mask):
    """Require a common time axis with usable values on every retained channel."""
    if data.ndim != 2 or good_mask.shape != (len(data),) or not good_mask.any():
        raise ValueError("Select at least one usable channel with good_channel_mask.")
    valid = np.isfinite(data[good_mask]).all(axis=0)
    if "sample_clean_mask" in z:
        mask = z["sample_clean_mask"]
        if mask.shape != valid.shape or mask.dtype.kind != "b":
            raise ValueError("sample_clean_mask must contain one boolean per time sample.")
        valid &= mask
    return valid


def assess_and_preprocess_signal(
    raw_npz_path: str | Path,
    output_dir: str | Path,
    *,
    entry: str = "human/eeg",
    bandpass_hz: tuple[float, float] | None = None,
    notch_hz: float | None = 50.0,
    apply_car: bool = True,
    regress_eog: bool = True,
    impedance_bad_kohm: float = 100.0,
    artifact_ptp_uv: float = 180.0,
) -> dict[str, Any]:
    """Assess raw neural acquisition quality, apply standard physiological preprocessing, and save QC comparisons.

    Expected keys in raw_npz_path:
      - data: float32 [C, T] in Volts (if passed in uV with input_unit='uV', converted automatically)
      - fs: float sampling rate in Hz
      - optional input_unit (or unit): 'V' (default) or 'uV'
      - optional channel_names: str [C]
      - optional timestamps_s: float64 [T]
      - optional impedance_ohms: float64 [C] (electrode impedance in Ohms)
      - optional eog_data: float32 [C_eog, T] in same voltage unit (for ocular blink regression)
      - optional stage_json: JSON string of [{'label': str, 'start_s': float, 'end_s': float}, ...]

    clean_neuro_signal.npz contains the filtered signal and sample_clean_mask for spectral analysis.
    brainmu_clean_input.npz keeps the input waveform in volts for tokenization,
    with bad channels and missing samples marked as NaN.
    """
    src_p = Path(raw_npz_path).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    with np.load(src_p, allow_pickle=False) as z:
        x_in = np.asarray(z["data"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).reshape(-1)[0])
        if x_in.ndim != 2 or not x_in.size or not np.isfinite(fs) or fs <= 0:
            raise ValueError("Expected non-empty data [C, T] and a finite positive fs in Hz.")
        unit_value = z.get("input_unit", z.get("unit"))
        in_unit = str(np.asarray(unit_value).item()).strip() if unit_value is not None else None
        ch_names = (
            [str(c) for c in np.asarray(z["channel_names"]).reshape(-1).tolist()]
            if "channel_names" in z
            else [f"Ch{i:03d}" for i in range(x_in.shape[0])]
        )
        ts = (
            np.asarray(z["timestamps_s"], dtype=np.float64)
            if "timestamps_s" in z
            else float(np.asarray(z.get("t_start_s", 0.)).item()) + np.arange(x_in.shape[1], dtype=np.float64) / fs
        )
        geometry = {key: z[key] for key in ("channel_regions", "channel_xyz", "space", "xyz_unit") if key in z}
        imp_ohms = np.asarray(z["impedance_ohms"], dtype=np.float64) if "impedance_ohms" in z else None
        eog_in = np.asarray(z["eog_data"], dtype=np.float64) if "eog_data" in z else None
        stages = json.loads(str(np.asarray(z["stage_json"]).item())) if "stage_json" in z else None

    if len(ch_names) != x_in.shape[0] or len(set(ch_names)) != len(ch_names):
        raise ValueError("Provide one distinct channel name per row.")
    if ts.shape != (x_in.shape[1],) or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
        raise ValueError("timestamps_s must contain one finite, strictly increasing time per sample.")
    if (np.diff(ts) > 1.5 / fs).any():
        raise ValueError("Sampling gap in timestamps_s. Insert missing voltage samples as NaN on the regular clock.")
    if imp_ohms is not None and imp_ohms.shape != (len(ch_names),):
        raise ValueError("Provide one impedance_ohms value per channel.")
    unit = in_unit.casefold().replace("μ", "u") if in_unit is not None else "v"
    if unit in ("uv", "microvolt", "microvolts"):
        scale_to_v = 1e-6
    elif unit in ("v", "volt", "volts"):
        scale_to_v = 1.0
    else:
        raise ValueError(f"Expected EEG voltage in V or uV, got {in_unit!r}.")
    finite_mask = np.isfinite(x_in)
    has_samples = finite_mask.any(axis=1)
    if not has_samples.any():
        raise ValueError("No usable EEG channels. All samples are missing.")
    x_in[~finite_mask] = np.nan
    # Keep the legacy microvolt heuristic only for unlabelled recordings.
    auto_rescaled = False
    if in_unit is None and entry.endswith(("eeg", "ieeg")):
        if np.median(np.nanstd(x_in[has_samples], axis=1)) > 0.05:
            scale_to_v = 1e-6
            auto_rescaled = True
    raw_v = x_in * scale_to_v
    if scale_to_v != 1.0 and eog_in is not None:
        eog_in = eog_in * scale_to_v

    n_ch, n_t = raw_v.shape
    dur_s = float(ts[-1] - ts[0]) if n_t > 1 else n_t / fs

    if bandpass_hz is None:
        if entry in ("human/ieeg", "monkey/ieeg", "human/meg"):
            f_lo, f_hi = 0.5, min(120.0, 0.45 * fs)
        else:
            f_lo, f_hi = 0.5, min(45.0, 0.45 * fs)
    else:
        f_lo, f_hi = float(bandpass_hz[0]), min(float(bandpass_hz[1]), 0.45 * fs)

    # --- Step 1: Raw Acquisition Quality Assessment ---
    nan_frac_ch = 1.0 - finite_mask.mean(axis=1)
    x_filled = raw_v.copy()
    for i in np.flatnonzero(nan_frac_ch > 0):
        x_filled[i, ~finite_mask[i]] = np.nanmedian(raw_v[i]) if has_samples[i] else 0.0

    ch_dc_mv = np.mean(x_filled, axis=1) * 1e3
    x_zero_dc = x_filled - np.mean(x_filled, axis=1, keepdims=True)
    ch_std_uv = np.std(x_zero_dc, axis=1) * 1e6

    nper = min(int(round(2.0 * fs)), n_t)
    freqs, psd_raw = sp_signal.welch(x_zero_dc * 1e6, fs=fs, nperseg=max(32, nper), axis=1)  # uV^2 / Hz
    psd_raw_med = np.median(psd_raw, axis=0)
    snr_50_db = _line_noise_snr_db(freqs, psd_raw_med, 50.0)
    snr_60_db = _line_noise_snr_db(freqs, psd_raw_med, 60.0)
    dominant_line_hz = 50.0 if snr_50_db >= snr_60_db else 60.0
    dominant_line_db = max(snr_50_db, snr_60_db)

    phys_p_med = float(np.sum(psd_raw_med[(freqs >= 0.5) & (freqs <= 45.0)]))
    hf_p_med = float(np.sum(psd_raw_med[freqs > 45.0])) if (freqs > 45.0).any() else 0.0

    # Limit mains interference when estimating correlations between nearby channels.
    sos_probe = sp_signal.butter(4, [max(0.5, f_lo), min(40.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    x_probe = sp_signal.sosfiltfilt(sos_probe, x_zero_dc, axis=1)
    probe_std = np.std(x_probe, axis=1) * 1e6
    z_std = _robust_mad_z(np.log10(np.maximum(probe_std, 1e-4)))

    # The spatial outlier criterion needs at least eight channels.
    if n_ch >= 8:
        with np.errstate(invalid="ignore", divide="ignore"):
            corr_mat = np.nan_to_num(np.corrcoef(x_probe), nan=0.0)
        np.fill_diagonal(corr_mat, 0.0)
        top3_abs_corr = np.sort(np.abs(corr_mat), axis=1)[:, -3:].mean(axis=1)

    bad_reasons: dict[str, list[str]] = {}
    low_correlation: list[str] = []
    imp_kohm = imp_ohms / 1e3 if imp_ohms is not None else None
    for i, cname in enumerate(ch_names):
        reasons = []
        if nan_frac_ch[i] > 0.20:
            reasons.append(f"missing_samples({nan_frac_ch[i]*100:.1f}%)")
        if ch_std_uv[i] < 0.05:
            reasons.append("flatline_dead_channel")
        if imp_kohm is not None and imp_kohm[i] > impedance_bad_kohm:
            reasons.append(f"high_impedance({imp_kohm[i]:.0f}kOhm)")
        if z_std[i] > 4.5 or probe_std[i] > 250.0:
            reasons.append(f"extreme_noise_std({probe_std[i]:.1f}uV)")
        if reasons:
            bad_reasons[cname] = reasons
        elif n_ch >= 8 and top3_abs_corr[i] < 0.18:
            # Independent electrodes can record useful signals, especially in iEEG.
            low_correlation.append(cname)

    good_mask = np.array([ch not in bad_reasons for ch in ch_names], dtype=bool)
    if not good_mask.any():
        raise ValueError("No usable EEG channels after quality checks. Check input units, missing samples and impedance.")

    is_raw_signal = bool(np.median(np.abs(ch_dc_mv)) > 0.2 or dominant_line_db > 6.0 or (hf_p_med / max(phys_p_med, 1e-12)) > 0.25)

    applied_steps = ["DC offset removal per channel"]
    eff_notch = notch_hz if notch_hz is not None else (dominant_line_hz if dominant_line_db > 5.0 else None)
    notched_freqs = []
    if eff_notch and eff_notch > 0:
        h_freq = eff_notch
        while h_freq < 0.48 * fs:
            notched_freqs.append(h_freq)
            if h_freq > f_hi + 60.0:
                break
            h_freq += eff_notch
    notches = [sp_signal.iirnotch(hz, Q=30.0, fs=fs) for hz in notched_freqs]
    if notched_freqs:
        applied_steps.append(f"Zero-phase notch filter at {notched_freqs} Hz (Q=30)")

    sos_bp = sp_signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
    applied_steps.append(f"Zero-phase 4th-order Butterworth bandpass [{f_lo:.1f}, {f_hi:.1f}] Hz")
    use_car = apply_car and good_mask.sum() >= 4
    if use_car:
        applied_steps.append(f"Common Average Reference (CAR) across {int(good_mask.sum())}/{n_ch} good channels")

    sample_clean_mask = finite_mask[good_mask].all(axis=0)
    use_eog = regress_eog and eog_in is not None and eog_in.size > 0
    if use_eog:
        if eog_in.ndim != 2 or eog_in.shape[1] != n_t:
            raise ValueError("Provide eog_data [channels, time] on the EEG sampling clock.")
        sample_clean_mask &= np.isfinite(eog_in).all(axis=0)
        applied_steps.append(f"Linear ocular artifact regression using {eog_in.shape[0]} EOG channel(s)")
    n_missing = int((~sample_clean_mask).sum())

    def denoise(run):
        x = x_filled[:, run]
        x = x - x.mean(axis=1, keepdims=True)
        for b_n, a_n in notches:
            x = sp_signal.filtfilt(b_n, a_n, x, axis=1)
        x = sp_signal.sosfiltfilt(sos_bp, x, axis=1)
        if use_car:
            x -= x[good_mask].mean(axis=0, keepdims=True)
        if use_eog:
            eog = np.where(np.isfinite(eog_in[:, run]), eog_in[:, run], 0.0)
            eog = sp_signal.sosfiltfilt(sos_bp, eog - eog.mean(axis=1, keepdims=True), axis=1)
            cov = eog @ eog.T + 1e-8 * np.eye(len(eog))
            beta = np.linalg.solve(cov, eog @ x[good_mask].T).T
            x[good_mask] -= beta @ eog
        return x

    # The first pass uses filled gaps only to detect artifacts and plot acquisition QC.
    x_clean = denoise(slice(None))
    # Scan non-overlapping one-second intervals on good channels.
    win_pts = max(1, int(round(1.0 * fs)))
    n_sec_wins = max(1, int(np.ceil(n_t / win_pts)))
    win_max_ptp_uv = np.zeros(n_sec_wins, dtype=np.float32)
    good_view = x_clean[good_mask] * 1e6  # uV
    for wi in range(n_sec_wins):
        s0, s1 = wi * win_pts, min(n_t, (wi + 1) * win_pts)
        seg = good_view[:, s0:s1]
        win_max_ptp_uv[wi] = float(np.percentile(np.ptp(seg, axis=1), 95)) if seg.size else 0.0
    med_1s_ptp = float(np.median(win_max_ptp_uv)) if win_max_ptp_uv.size else 30.0
    dyn_thresh_uv = min(350.0, max(artifact_ptp_uv, 3.0 * med_1s_ptp))

    artifact_intervals: list[dict[str, float]] = []
    for wi in range(n_sec_wins):
        s0, s1 = wi * win_pts, min(n_t, (wi + 1) * win_pts)
        ptp_95 = float(win_max_ptp_uv[wi])
        if ptp_95 > dyn_thresh_uv:
            sample_clean_mask[s0:s1] = False
            artifact_intervals.append(
                {"start_s": round(float(ts[s0]), 2), "end_s": round(float(ts[s1 - 1]), 2), "p95_ptp_uv": round(ptp_95, 1)}
            )

    _, psd_clean = sp_signal.welch(x_clean[good_mask] * 1e6, fs=fs, nperseg=max(32, nper), axis=1)
    psd_clean_med = np.median(psd_clean, axis=0)
    post_line_db = _line_noise_snr_db(freqs, psd_clean_med, dominant_line_hz)
    # Refilter each accepted run independently. Neither a gap nor an artifact may
    # contribute to a neighboring run via the zero-phase filters or EOG regression.
    if not sample_clean_mask.all():
        x_clean.fill(np.nan)
        for run in _filterable_runs(sample_clean_mask):
            x_clean[:, run] = denoise(run)
    win_clean_mask = np.logical_and.reduceat(sample_clean_mask, np.arange(0, n_t, win_pts))
    clean_window_ratio = float(win_clean_mask.mean())
    clean_std_uv = np.std(x_clean[:, sample_clean_mask], axis=1) * 1e6 if sample_clean_mask.any() else np.full(n_ch, np.nan)
    post_std_uv = round(float(np.median(clean_std_uv[good_mask])), 2) if sample_clean_mask.any() else None

    # --- Step 3: Save both clean neurophysiology array & brainµ-ready canonical .npz ---
    clean_neuro_npz = out_p / "clean_neuro_signal.npz"
    save_clean_kwargs: dict[str, Any] = {
        **geometry,
        "data": x_clean.astype(np.float32),
        "fs": np.float64(fs),
        "unit": "V",
        "channel_names": np.asarray(ch_names),
        "good_channel_mask": good_mask,
        "sample_clean_mask": sample_clean_mask,
        "window_clean_mask_1s": win_clean_mask,
        "timestamps_s": ts,
        "bandpass_hz": np.asarray([f_lo, f_hi], dtype=np.float64),
    }
    if stages is not None:
        save_clean_kwargs["stage_json"] = json.dumps(stages, ensure_ascii=False)
    np.savez_compressed(clean_neuro_npz, **save_clean_kwargs)

    # The tokenizer was trained on voltage data before DC removal, filtering,
    # re-referencing or EOG regression. Preserve gaps that were filled for QC.
    x_for_brainmu = raw_v.astype(np.float32)
    x_for_brainmu[~good_mask, :] = np.nan
    brainmu_input_npz = out_p / "brainmu_clean_input.npz"
    np.savez_compressed(
        brainmu_input_npz,
        data=x_for_brainmu,
        fs=np.float64(fs),
        unit="V",
        channel_names=np.asarray(ch_names),
        good_channel_mask=good_mask,
        timestamps_s=ts,
        **geometry,
    )

    # Plot four panels summarizing signal quality and preprocessing.
    fig_path = out_p / "01_signal_quality_and_preprocessing.png"
    _render_preprocessing_figure(
        fig_path=fig_path,
        ch_names=ch_names,
        good_mask=good_mask,
        imp_kohm=imp_kohm,
        raw_std_uv=ch_std_uv,
        clean_std_uv=clean_std_uv,
        ts=ts,
        x_raw_zero_dc_uv=np.where(finite_mask, x_zero_dc * 1e6, np.nan),
        x_clean_uv=x_clean * 1e6,
        freqs=freqs,
        psd_raw_med=psd_raw_med,
        psd_clean_med=psd_clean_med,
        f_hi_plot=min(80.0, 0.48 * fs),
        win_max_ptp_uv=win_max_ptp_uv,
        dyn_thresh_uv=dyn_thresh_uv,
        clean_window_ratio=clean_window_ratio,
        win_clean_mask=win_clean_mask,
        stages=stages,
    )

    report = {
        "status": "ok",
        "inferred_input_state": "raw_unprocessed_acquisition" if is_raw_signal else "partially_or_fully_preprocessed",
        "auto_rescaled_from_uV_to_V": auto_rescaled,
        "model_input_processing": {
            "source": "input_waveform",
            "input_unit": in_unit,
            "scale_to_volts": scale_to_v,
            "missing_samples_and_bad_channels": "NaN",
            "denoised": False,
        },
        "scientific_explanation": {
            "what_and_why": (
                "Use clean_neuro_signal.npz for spectral analysis. For tokenization, brainmu_clean_input.npz "
                "preserves the original waveform in volts and masks bad channels and missing samples as NaN."
            ),
            "how_computed": (
                f"Checked missing samples, flatlines, amplitude outliers and any impedance readings "
                f"(threshold {impedance_bad_kohm:.0f} kOhm). "
                + ("Low cross-channel correlation is advisory. " if n_ch >= 8 else "")
                + f"Applied {' -> '.join(applied_steps)} to the spectral analysis signal. "
                f"Scanned 1.0 s windows on good channels with a 95th-percentile peak-to-peak threshold of {dyn_thresh_uv:.1f} uV. "
                "The PSD and line-noise checks use filled samples. Spectral analysis uses independently filtered "
                "runs of at least 28 samples with all retained channels and any EOG regressors present."
            ),
        },
        "raw_quality_metrics": {
            "n_total_channels": n_ch,
            "n_good_channels": int(good_mask.sum()),
            "n_bad_channels": int((~good_mask).sum()),
            "bad_channels_detail": bad_reasons,
            "retained_low_correlation_channels": low_correlation,
            "sampling_rate_hz": fs,
            "duration_s": round(dur_s, 2),
            "median_dc_offset_mV": round(float(np.median(np.abs(ch_dc_mv))), 3),
            "raw_median_channel_rms_uV": round(float(np.median(ch_std_uv)), 2),
            "line_noise_freq_hz": dominant_line_hz,
            "raw_line_noise_peak_snr_dB": round(dominant_line_db, 2),
            "median_impedance_kOhm": round(float(np.median(imp_kohm)), 1) if imp_kohm is not None else None,
        },
        "post_preprocessing_quality": {
            "applied_pipeline": applied_steps,
            "physiological_passband_hz": [f_lo, f_hi],
            "clean_median_channel_rms_uV": post_std_uv,
            "n_missing_samples": n_missing,
            "n_clean_samples": int(sample_clean_mask.sum()),
            "residual_line_noise_snr_dB": round(post_line_db, 2),
            "clean_1s_window_ratio": round(clean_window_ratio, 4),
            "clean_1s_window_percent": f"{clean_window_ratio * 100:.1f}%",
            "flagged_artifact_intervals": artifact_intervals[:15],
        },
        "outputs": {
            "clean_neuro_signal_npz": str(clean_neuro_npz),
            "brainmu_clean_input_npz": str(brainmu_input_npz),
            "figure_path": str(fig_path),
        },
    }
    report["report_path"] = str(out_p / "qc_preprocessing_report.json")
    (out_p / "qc_preprocessing_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _render_preprocessing_figure(
    *,
    fig_path: Path,
    ch_names: list[str],
    good_mask: np.ndarray,
    imp_kohm: np.ndarray | None,
    raw_std_uv: np.ndarray,
    clean_std_uv: np.ndarray,
    ts: np.ndarray,
    x_raw_zero_dc_uv: np.ndarray,
    x_clean_uv: np.ndarray,
    freqs: np.ndarray,
    psd_raw_med: np.ndarray,
    psd_clean_med: np.ndarray,
    f_hi_plot: float,
    win_max_ptp_uv: np.ndarray,
    dyn_thresh_uv: float,
    clean_window_ratio: float,
    win_clean_mask: np.ndarray,
    stages: list[dict] | None,
) -> None:
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=150)
    n_ch = len(ch_names)
    n_good = int(good_mask.sum())
    n_bad = n_ch - n_good
    fig.suptitle(
        f"Stage 1 · Raw Signal Quality Assessment & Standard Preprocessing ({n_good}/{n_ch} Good Channels, {clean_window_ratio*100:.1f}% Clean Windows)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Channel Quality (Impedance or Raw vs Clean RMS)
    ax_a = axes[0, 0]
    idx_x = np.arange(n_ch)
    if imp_kohm is not None:
        disp_imp = np.minimum(imp_kohm, 250.0)
        colors = [PALETTE["blue"] if g else PALETTE["bad_red"] for g in good_mask]
        ax_a.bar(idx_x, disp_imp, color=colors, width=0.85, alpha=0.88)
        ax_a.axhline(100.0, color=PALETTE["bad_red"], ls="--", lw=1.1, label="Bad threshold (100 kOhm)")
        ax_a.axhline(50.0, color=PALETTE["amber"], ls=":", lw=1.0, label="Warn (50 kOhm)")
        ax_a.set_ylabel("Electrode Impedance (kOhm, capped at 250)")
        ax_a.set_title(f"A. Electrode Contact Quality (Good={n_good}, Bad/Excluded={n_bad})")
    else:
        ax_a.plot(idx_x, np.minimum(raw_std_uv, 300.0), "o-", ms=3.5, lw=1.0, color=PALETTE["slate"], alpha=0.7, label="Raw RMS (uV)")
        ax_a.plot(idx_x[good_mask], clean_std_uv[good_mask], "o", ms=4.0, color=PALETTE["teal"], label="Preprocessed Good Ch RMS (uV)")
        if (~good_mask).any():
            ax_a.plot(idx_x[~good_mask], np.minimum(raw_std_uv[~good_mask], 300.0), "x", ms=6.5, mew=1.8, color=PALETTE["bad_red"], label=f"Excluded Bad Ch ({n_bad})")
        ax_a.set_ylabel("Channel RMS Amplitude (uV)")
        ax_a.set_title(f"A. Channel Amplitude Stability (Good={n_good}, Excluded={n_bad})")
    step_lbl = max(1, n_ch // 12)
    ax_a.set_xticks(idx_x[::step_lbl])
    ax_a.set_xticklabels([ch_names[i] for i in idx_x[::step_lbl]], rotation=30, ha="right")
    ax_a.legend(loc="upper right")
    despine(ax_a)

    # Panel B: Raw (DC-removed) vs Preprocessed Clean Waveforms on 4 representative good channels
    ax_b = axes[0, 1]
    preferred = ["C3", "Cz", "C4", "Pz", "Oz", "Fp1", "F3", "P3"]
    good_indices = np.flatnonzero(good_mask).tolist()
    rep_idx: list[int] = []
    for pname in preferred:
        if pname in ch_names:
            ci = ch_names.index(pname)
            if good_mask[ci] and ci not in rep_idx:
                rep_idx.append(ci)
        if len(rep_idx) >= 4:
            break
    if len(rep_idx) < min(4, len(good_indices)):
        for ci in np.linspace(0, len(good_indices) - 1, min(4, len(good_indices)), dtype=int):
            if good_indices[ci] not in rep_idx:
                rep_idx.append(good_indices[ci])

    # Show an informative 8-second slice (covering transition if recording > 8s)
    t_rel = ts - ts[0]
    t_mid = min(max(0.0, 0.45 * float(t_rel[-1]) - 2.0), max(0.0, float(t_rel[-1]) - 8.0))
    sel_t = (t_rel >= t_mid) & (t_rel <= t_mid + 8.0)
    spacing = 80.0
    for row_k, ci in enumerate(rep_idx[:4]):
        y_base = row_k * spacing
        raw_seg = np.clip(x_raw_zero_dc_uv[ci, sel_t], -45.0, 45.0)
        cln_seg = np.clip(x_clean_uv[ci, sel_t], -45.0, 45.0)
        ax_b.plot(t_rel[sel_t], raw_seg + y_base, color="#A0AEC0", lw=0.85, alpha=0.85, label="Raw (DC-removed)" if row_k == 0 else None)
        ax_b.plot(t_rel[sel_t], cln_seg + y_base, color=PALETTE["navy"], lw=1.15, label="Denoised for spectral analysis" if row_k == 0 else None)
    ax_b.set_yticks([k * spacing for k in range(len(rep_idx[:4]))])
    ax_b.set_yticklabels([f"{ch_names[ci]}" for ci in rep_idx[:4]])
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Representative Channels (+/-45 uV clip)")
    ax_b.set_title("B. Waveform Denoising Comparison (8 s Zoom)")
    ax_b.legend(loc="upper right")
    despine(ax_b)

    # Restrict the PSD plot to the frequency range of interest.
    ax_c = axes[1, 0]
    f_sel = (freqs >= 0.5) & (freqs <= f_hi_plot)
    ax_c.plot(freqs[f_sel], 10.0 * np.log10(np.maximum(psd_raw_med[f_sel], 1e-12)), color="#718096", lw=1.3, alpha=0.85, label="Raw Median PSD")
    ax_c.plot(freqs[f_sel], 10.0 * np.log10(np.maximum(psd_clean_med[f_sel], 1e-12)), color=PALETTE["teal"], lw=1.8, label="Preprocessed Good-Ch PSD")
    band_shades = [("#EBF8FF", 0.5, 4, "δ"), ("#E6FFFA", 4, 8, "θ"), ("#FEFCBF", 8, 13, "α/μ"), ("#FAF5FF", 13, 30, "β"), ("#FFF5F5", 30, 45, "γ")]
    ylo_c, yhi_c = ax_c.get_ylim()
    for bcol, b0, b1, blbl in band_shades:
        if b0 < f_hi_plot:
            ax_c.axvspan(b0, min(b1, f_hi_plot), color=bcol, alpha=0.42, zorder=0)
            ax_c.text(0.5 * (b0 + min(b1, f_hi_plot)), yhi_c - 0.06 * (yhi_c - ylo_c), blbl, ha="center", va="top", fontsize=8.5, color="#4A5568")
    ax_c.axvline(50.0, color=PALETTE["bad_red"], ls=":", lw=1.0, alpha=0.7, label="50 Hz Mains Line")
    ax_c.set_xlim(0.5, f_hi_plot)
    ax_c.set_xlabel("Frequency (Hz) — Physiological & Line-Noise Range Only")
    ax_c.set_ylabel("Power Spectral Density (dB re: 1 uV²/Hz)")
    ax_c.set_title("C. Acquisition QC Spectra (Gaps Filled)")
    ax_c.legend(loc="upper right")
    despine(ax_c)

    # Panel D: Timeline Artifact Scan & Experimental Stages
    ax_d = axes[1, 1]
    t_wins = np.arange(len(win_max_ptp_uv)) + 0.5
    bar_cols = [PALETTE["teal"] if clean else PALETTE["vermilion"] for clean in win_clean_mask]
    ax_d.bar(t_wins, win_max_ptp_uv, width=0.82, color=bar_cols, alpha=0.85)
    ax_d.axhline(dyn_thresh_uv, color=PALETTE["bad_red"], ls="--", lw=1.2, label=f"Artifact threshold ({dyn_thresh_uv:.0f} uV ptp)")
    ax_d.set_ylim(0, max(dyn_thresh_uv * 1.45, float(np.max(win_max_ptp_uv)) * 1.18))
    draw_stage_spans(ax_d, stages, shade=True, label_top=True)
    ax_d.set_xlabel("Recording Time (s)")
    ax_d.set_ylabel("95th-Pct Peak-to-Peak Amplitude (uV)")
    ax_d.set_title(f"D. Temporal Artifact Scan & Task Stages ({clean_window_ratio*100:.1f}% Clean)")
    ax_d.legend(loc="lower right")
    despine(ax_d)

    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(fig_path)
    plt.close(fig)
