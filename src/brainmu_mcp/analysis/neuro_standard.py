from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import uniform_filter1d

from ..plot_style import PALETTE, apply_pub_style, despine, draw_stage_spans
from ..representations.alignment import left_edge
from .preprocessing import EEG_PHYSIOLOGICAL_BANDS, _accepted_samples, _filterable_runs
from .stages import assign_stages


def _anatomical_roi_groups(ch_names: list[str], good_mask: np.ndarray, regions=None) -> dict[str, list[int]]:
    if regions is not None:
        if regions.shape != (len(ch_names),) or regions.dtype.kind != "U":
            raise ValueError("channel_regions requires one string per channel.")
        labeled = {}
        for i, region in enumerate(regions):
            if region and good_mask[i]:
                labeled.setdefault(str(region), []).append(i)
        return labeled or {"All Good Channels": np.flatnonzero(good_mask).tolist()}
    rois: dict[str, list[int]] = {
        "Sensorimotor (FC/C/CP)": [],
        "Occipital-Parietal (P/PO/O)": [],
        "Frontal (Fp/AF/F)": [],
        "Temporal (FT/T/TP)": [],
    }
    for idx, raw_name in enumerate(ch_names):
        if not good_mask[idx]:
            continue
        u = raw_name.upper()
        if u.startswith(("C1", "C2", "C3", "C4", "C5", "C6", "CZ", "FC", "CP", "FCC", "CCP", "CFC")):
            rois["Sensorimotor (FC/C/CP)"].append(idx)
        elif u.startswith(("O1", "O2", "OZ", "PO", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "PZ", "PPO", "CPP")):
            rois["Occipital-Parietal (P/PO/O)"].append(idx)
        elif u.startswith(("FP", "AF", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "FZ", "AFF", "FFC", "FFT")):
            rois["Frontal (Fp/AF/F)"].append(idx)
        elif u.startswith(("T7", "T8", "FT", "TP", "FTT", "TTP", "TPP")):
            rois["Temporal (FT/T/TP)"].append(idx)
    non_empty = {k: v for k, v in rois.items() if v}
    if not non_empty:
        non_empty["All Good Channels"] = np.flatnonzero(good_mask).tolist()
    return non_empty


def _band_envelope_power_uv2(x_uv: np.ndarray, fs: float, f0: float, f1: float) -> np.ndarray:
    """Instantaneous band power [C, T] in uV^2 via zero-phase bandpass + Hilbert analytic amplitude^2."""
    sos = sp_signal.butter(4, [f0, min(f1, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    xf = sp_signal.sosfiltfilt(sos, x_uv, axis=-1)
    analytic = sp_signal.hilbert(xf, axis=-1)
    return np.abs(analytic) ** 2


def run_standard_neuro_analysis(
    clean_npz_path: str | Path,
    output_dir: str | Path,
    *,
    primary_roi: str = "Sensorimotor (FC/C/CP)",
    baseline_window_s: tuple[float, float] | None = None,
    peripheral_npz_path: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize baseline-relative spectra and band envelopes over a recording and its stages.

    Baseline times are seconds from the recording start. By default use the first stage
    or, without stages, the first quarter of the recording up to five seconds.
    """
    src_p = Path(clean_npz_path).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    with np.load(src_p, allow_pickle=False) as z:
        x_v = np.asarray(z["data"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).reshape(-1)[0])
        ch_names = [str(c) for c in np.asarray(z["channel_names"]).reshape(-1).tolist()]
        good_mask = np.asarray(z["good_channel_mask"], dtype=bool) if "good_channel_mask" in z else np.ones(len(ch_names), dtype=bool)
        has_mask = "sample_clean_mask" in z
        sample_clean = _accepted_samples(z, x_v, good_mask)
        ts = (np.asarray(z["timestamps_s"], dtype=np.float64) if "timestamps_s" in z else
              float(z.get("t_start_s", 0.)) + np.arange(x_v.shape[1]) / fs)
        regions = z.get("channel_regions")
        stages = json.loads(str(np.asarray(z["stage_json"]).item())) if "stage_json" in z else None

    if (not np.isfinite(fs) or fs <= 0 or not ts.size or ts.shape != x_v.shape[1:] or not np.isfinite(ts).all()
            or (np.diff(ts) <= 0).any() or (np.diff(ts) > 1.5 / fs).any()):
        raise ValueError("Spectral analysis requires increasing timestamps_s without sampling gaps.")
    runs = _filterable_runs(sample_clean)
    t_rel = ts - ts[0]
    if stages is not None:
        # Shift stages to relative time if needed
        t0_abs = float(ts[0])
        if stages and stages[0]["start_s"] > 1e6:
            stages = [{**s, "start_s": s["start_s"] - t0_abs, "end_s": s["end_s"] - t0_abs} for s in stages]

    if stages:
        stage_ids, labels = assign_stages(t_rel, stages)
    if baseline_window_s is not None:
        b0, b1 = baseline_window_s
    elif stages and len(stages) >= 1:
        b0, b1 = float(stages[0]["start_s"]), float(stages[0]["end_s"])
    else:
        b0, b1 = 0.0, min(5.0, 0.25 * float(t_rel[-1]))

    if not np.isfinite([b0, b1]).all() or b0 >= b1:
        raise ValueError("Use finite baseline_window_s [start, end) in seconds from the recording start.")
    baseline = (t_rel >= left_edge(b0)) & (t_rel < left_edge(b1))
    base_samp_sel = baseline & sample_clean
    if not base_samp_sel.any():
        raise ValueError("No usable samples in the requested baseline. Check the interval and sample_clean_mask.")

    x_uv = x_v * 1e6
    rois = _anatomical_roi_groups(ch_names, good_mask, regions)
    roi_key = primary_roi if primary_roi in rois else next(iter(rois))
    roi_idx = rois[roi_key]
    occ_idx = rois.get("Occipital-Parietal (P/PO/O)")

    # 1. Time-Frequency Spectrogram (1 - 45 Hz) on primary ROI, dB normalized to Baseline
    nper = min(max(64, int(round(1.0 * fs))), x_uv.shape[1] // 2)
    nover = int(0.8 * nper)
    f_tf, t_tf, sxx = sp_signal.spectrogram(x_uv[roi_idx], fs=fs, nperseg=nper, noverlap=nover, axis=-1)
    sxx_roi = np.median(sxx, axis=0)  # [F, T_tf] median across ROI channels
    f_keep = (f_tf >= 1.0) & (f_tf <= min(45.0, 0.45 * fs))
    f_tf = f_tf[f_keep]
    sxx_roi = sxx_roi[f_keep]

    # Each spectrogram column uses nper consecutive samples. The full
    # support must pass the mask even when the center passes on its own.
    starts = np.arange(len(t_tf)) * (nper - nover)
    rejected = np.r_[0, np.cumsum(~sample_clean)]
    clean_frames = rejected[starts + nper] == rejected[starts]
    sxx_roi[:, ~clean_frames] = np.nan
    base_tf_sel = clean_frames & baseline[starts] & baseline[starts + nper - 1]
    if not base_tf_sel.any():
        raise ValueError("No fully usable spectrogram frame inside the requested baseline. "
                         "Choose a longer baseline or check sample_clean_mask.")
    base_pow = np.median(sxx_roi[:, base_tf_sel], axis=1, keepdims=True) + 1e-15
    spectrogram_db = 10.0 * np.log10(np.maximum(sxx_roi, 1e-15) / base_pow)

    # Keep rejected samples out of the bandpass, Hilbert transform and smoothing.
    def band_power_db(indices, f0, f1):
        power = np.full(len(t_rel), np.nan)
        for run in runs:
            envelope = _band_envelope_power_uv2(x_uv[indices, run], fs, f0, f1).mean(axis=0)
            power[run] = uniform_filter1d(envelope, size=max(1, round(0.5 * fs)))
        reference = float(np.median(power[base_samp_sel]))
        return 10.0 * np.log10(np.maximum(power, 1e-12) / max(reference, 1e-12))

    band_powers_roi_db = {
        name: band_power_db(roi_idx, f0, f1)
        for name, f0, f1 in EEG_PHYSIOLOGICAL_BANDS if f0 < 0.45 * fs
    }
    occ_alpha_db = None
    if occ_idx and occ_idx != roi_idx and 8.0 < 0.45 * fs:
        occ_alpha_db = band_power_db(occ_idx, 8.0, 13.0)

    # Optional peripheral signal (e.g. Wrist EMG RMS envelope)
    periph_trace = None
    periph_t = None
    periph_label = None
    if peripheral_npz_path:
        with np.load(Path(peripheral_npz_path).expanduser(), allow_pickle=False) as pz:
            px = np.asarray(pz["data"], dtype=np.float64).squeeze()
            if px.ndim != 1 or len(px) < 2 or not np.isfinite(px).all():
                raise ValueError("Provide a single finite peripheral trace.")
            pts = np.asarray(pz["timestamps_s"], dtype=np.float64) if "timestamps_s" in pz else None
            if pts is not None and (pts.shape != px.shape or not np.isfinite(pts).all() or (np.diff(pts) <= 0).any()):
                raise ValueError("Provide one increasing finite timestamp per peripheral sample.")
            if pts is None and "fs" not in pz:
                raise ValueError("Supply timestamps_s or fs in the peripheral file.")
            pfs = float(pz["fs"].item()) if "fs" in pz else 1 / np.median(np.diff(pts))
            if not np.isfinite(pfs) or pfs <= 0 or (pts is not None and (np.diff(pts) > 1.5 / pfs).any()):
                raise ValueError("Peripheral RMS requires a positive sampling rate and continuous coverage.")
            periph_t = (pts if pts is not None else float(pz.get("t_start_s", ts[0])) + np.arange(len(px)) / pfs) - ts[0]
            pvar = str(pz.get("variable", "peripheral"))
            punit = str(pz.get("input_unit", pz.get("unit", ""))).strip()
        px -= px.mean()
        if pvar.lower() == "emg" and pfs > 50.0:
            sos_emg = sp_signal.butter(4, [20.0, min(200.0, 0.45 * pfs)], btype="bandpass", fs=pfs, output="sos")
            px = sp_signal.sosfiltfilt(sos_emg, px)
        if punit.casefold() in ("v", "volt", "volts"):
            px *= 1e6
            punit = "uV"
        elif punit.casefold().replace("μ", "u") in ("uv", "microvolt", "microvolts"):
            punit = "uV"
        win_p = min(len(px), max(1, round(0.25 * pfs)))
        periph_trace = np.sqrt(np.convolve(px**2, np.ones(win_p) / win_p, mode="same"))
        periph_label = f"{pvar.upper()} RMS" + (f" ({punit})" if punit else "")

    # Group repeated labels by pooling accepted samples and retain each block.
    stage_modulation: dict[str, dict[str, Any]] = {}
    minimum = max(10, int(0.2 * fs))

    def summarize(samples):
        used = samples[sample_clean[samples]]
        enough = len(used) >= minimum
        db = {name: float(np.median(values[used])) for name, values in band_powers_roi_db.items()} if enough else {}
        return {
            "status": "ok" if enough else "insufficient_samples",
            "n_samples": len(samples),
            "n_clean_samples": len(used),
            "n_used_samples": len(used) if enough else 0,
            "clean_sample_ratio": round(len(used) / len(samples), 3),
            "bands_db_vs_baseline": {name: round(v, 2) for name, v in db.items()},
            "bands_pct_change_vs_baseline": {name: round(100 * (10 ** (v / 10) - 1), 1) for name, v in db.items()},
        }

    if stages:
        blocks: dict[str, list] = {name: [] for name in labels}
        for st in stages:
            label = str(st["label"])
            s0, s1 = float(st["start_s"]), float(st["end_s"])
            start, stop = np.searchsorted(t_rel, left_edge(np.array([s0, s1])))
            if start == stop:
                raise ValueError(f"Stage {label} has no samples. Use seconds relative to the start of this recording.")
            block = summarize(np.arange(start, stop))
            block["interval_s"] = [s0, s1]
            if periph_trace is not None:
                psel = (periph_t >= s0) & (periph_t < s1)
                if psel.any():
                    rms = float(np.median(periph_trace[psel]))
                    if punit == "uV":
                        block["peripheral_rms_uV"] = round(rms, 2)
                    else:
                        block["peripheral_rms"] = rms
                        if punit:
                            block["peripheral_unit"] = punit
            blocks[label].append(block)
        for i, label in enumerate(labels):
            entries = blocks[label]
            stage_modulation[label] = entries[0] if len(entries) == 1 else {
                **summarize(np.flatnonzero(stage_ids == i)), "blocks": entries,
            }

    fig_path = out_p / "02_standard_spectral_and_event_alignment.png"
    _render_standard_neuro_figure(
        fig_path=fig_path,
        roi_key=roi_key,
        n_roi_ch=len(roi_idx),
        t_tf=t_tf,
        f_tf=f_tf,
        spectrogram_db=spectrogram_db,
        t_rel=t_rel,
        band_powers_roi_db=band_powers_roi_db,
        occ_alpha_db=occ_alpha_db,
        periph_t=periph_t,
        periph_trace=periph_trace,
        periph_label=periph_label,
        stages=stages,
        stage_modulation=stage_modulation,
    )

    report = {
        "status": "ok",
        "primary_roi": roi_key,
        "roi_source": "channel_regions" if regions is not None else "EEG channel-name heuristic",
        "roi_channel_counts": {k: len(v) for k, v in rois.items()},
        "baseline_window_s": [b0, b1],
        "baseline_source": "explicit" if baseline_window_s is not None else "first_stage" if stages else "recording_start",
        "sample_selection": {
            "sample_clean_mask_applied": has_mask,
            "baseline_samples": int(baseline.sum()),
            "baseline_used_samples": int(base_samp_sel.sum()),
            "baseline_spectrogram_frames": int(base_tf_sel.sum()),
            "minimum_stage_samples": minimum,
        },
        "scientific_explanation": {
            "what_and_why": (
                f"Measured changes in rhythmic power across stages in {roi_key} ({len(roi_idx)} channels)."
            ),
            "how_computed": (
                "The baseline uses fully accepted spectrogram frames inside the interval. "
                "Band filtering, Hilbert envelopes and smoothing use separate contiguous valid runs. "
                "Medians pool accepted samples by label. Repeated labels also report each block."
            ),
        },
        "stage_band_modulation": stage_modulation,
        "figure_path": str(fig_path),
    }
    report["report_path"] = str(out_p / "standard_neuro_report.json")
    (out_p / "standard_neuro_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _render_standard_neuro_figure(
    *,
    fig_path: Path,
    roi_key: str,
    n_roi_ch: int,
    t_tf: np.ndarray,
    f_tf: np.ndarray,
    spectrogram_db: np.ndarray,
    t_rel: np.ndarray,
    band_powers_roi_db: dict[str, np.ndarray],
    occ_alpha_db: np.ndarray | None,
    periph_t: np.ndarray | None,
    periph_trace: np.ndarray | None,
    periph_label: str | None,
    stages: list[dict] | None,
    stage_modulation: dict[str, dict[str, Any]],
) -> None:
    apply_pub_style()
    fig = plt.figure(figsize=(15.5, 9.2), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.05, 1.0])
    fig.suptitle(
        f"Stage 2 · Recording Spectra and Stage Power ({roi_key}, n={n_roi_ch} ch)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Time-frequency spectrogram
    ax_tf = fig.add_subplot(gs[0, :])
    vlim = min(8.0, max(3.5, float(np.nanpercentile(np.abs(spectrogram_db), 96))))
    pcm = ax_tf.pcolormesh(t_tf, f_tf, spectrogram_db, shading="gouraud", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax_tf.set_ylabel("Frequency (Hz)")
    ax_tf.set_title("A. Spectrogram Relative to Baseline")
    for y_b in (4.0, 8.0, 13.0, 30.0):
        if y_b < f_tf[-1]:
            ax_tf.axhline(y_b, color="black", ls=":", lw=0.7, alpha=0.45)
    draw_stage_spans(ax_tf, stages, shade=False, label_top=True)
    cbar = fig.colorbar(pcm, ax=ax_tf, pad=0.015, aspect=18)
    cbar.set_label("Power change (dB)")
    despine(ax_tf)

    # Panel B: Canonical Rhythm Time-Courses + Peripheral EMG Alignment
    ax_tc = fig.add_subplot(gs[1, 0])
    ds = max(1, len(t_rel) // 600)
    if "Alpha/Mu" in band_powers_roi_db:
        ax_tc.plot(t_rel[::ds], band_powers_roi_db["Alpha/Mu"][::ds], color=PALETTE["navy"], lw=1.6, label=f"{roi_key} Mu/Alpha (8-13 Hz)")
    if "Beta" in band_powers_roi_db:
        ax_tc.plot(t_rel[::ds], band_powers_roi_db["Beta"][::ds], color=PALETTE["teal"], lw=1.5, label=f"{roi_key} Beta (13-30 Hz)")
    if occ_alpha_db is not None:
        ax_tc.plot(t_rel[::ds], occ_alpha_db[::ds], color=PALETTE["purple"], lw=1.2, ls="--", alpha=0.85, label="Occipital-Parietal Alpha (8-13 Hz)")
    ax_tc.axhline(0.0, color="#4A5568", lw=0.9, ls=":")
    ax_tc.set_ylim(-9.5, 9.5)
    draw_stage_spans(ax_tc, stages, shade=True, label_top=False)
    ax_tc.set_xlabel("Time (s)")
    ax_tc.set_ylabel("Band Power Change (dB vs Baseline)")
    ax_tc.set_title("B. Band Power over Time")

    if periph_trace is not None and periph_t is not None:
        ax_emg = ax_tc.twinx()
        ds_p = max(1, len(periph_t) // 600)
        ax_emg.plot(periph_t[::ds_p], periph_trace[::ds_p], color=PALETTE["vermilion"], lw=1.25, alpha=0.75, label=periph_label)
        ax_emg.set_ylabel(periph_label or "EMG (uV)", color=PALETTE["vermilion"])
        ax_emg.tick_params(axis="y", labelcolor=PALETTE["vermilion"])
        ax_emg.spines["top"].set_visible(False)
        lines1, labels1 = ax_tc.get_legend_handles_labels()
        lines2, labels2 = ax_emg.get_legend_handles_labels()
        ax_tc.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=7.8)
    else:
        ax_tc.legend(loc="upper left", ncol=2)
    despine(ax_tc)

    # Panel C: Stage-by-Stage Canonical Band Modulation Bar Plot
    ax_bar = fig.add_subplot(gs[1, 1])
    st_names = [key for key, value in stage_modulation.items() if value["bands_db_vs_baseline"]]
    if st_names:
        b_keys = list(stage_modulation[st_names[0]]["bands_db_vs_baseline"])
        x_pos = np.arange(len(b_keys))
        width = 0.8 / max(1, len(st_names))
        st_cols = [PALETTE["slate"], PALETTE["blue"], PALETTE["vermilion"], PALETTE["teal"]]
        for si, sname in enumerate(st_names):
            vals = [stage_modulation[sname]["bands_db_vs_baseline"][bk] for bk in b_keys]
            offset = (si - (len(st_names) - 1) / 2.0) * width
            ax_bar.bar(x_pos + offset, vals, width=width * 0.92, color=st_cols[si % len(st_cols)], label=sname, alpha=0.9)
        ax_bar.axhline(0.0, color="#2D3748", lw=0.9)
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(b_keys, rotation=15)
        ax_bar.set_ylabel("Median Modulation (dB vs Baseline)")
        ax_bar.set_title("C. Band Power Shift Across Experimental Stages")
        ax_bar.legend(loc="best")
    elif stage_modulation:
        ax_bar.text(0.5, 0.5, "Insufficient accepted samples per stage", ha="center", va="center")
    despine(ax_bar)

    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(fig_path)
    plt.close(fig)
