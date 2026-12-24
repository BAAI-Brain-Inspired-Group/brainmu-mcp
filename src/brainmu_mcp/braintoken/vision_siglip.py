from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from ..representations.alignment import _identifiers, fit_clock, intervals, left_edge, pool_samples, save_result
from ..representations.bundle import bundle_file, read_manifest
from .runtime import ModelRuntime, get_runtime


def _extract_frames(
    media_path: Path,
    sample_fps: float = 2.0,
    t_range_s: tuple[float, float] | None = None,
    max_frames: int = 600,
) -> tuple[list[Image.Image], np.ndarray]:
    """Extract RGB PIL images and physical timestamps_s from video, image folder, or .npz."""
    if not np.isfinite(sample_fps) or sample_fps <= 0 or max_frames < 1:
        raise ValueError("sample_fps and max_frames must be positive.")

    def indices(ts, count):
        if ts.shape != (count,) or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
            raise ValueError("Expected a strictly increasing finite timestamp per image.")
        start, end = (0, count) if t_range_s is None else np.searchsorted(ts, left_edge(np.asarray(t_range_s)))
        if end <= start:
            raise ValueError("No frames in the requested interval. Check sync_points_s and clock coverage.")
        return np.linspace(start, end - 1, min(max_frames, end - start), dtype=int)

    if media_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        files = sorted(p for p in media_path.iterdir() if p.suffix.lower() in exts)
        if not files:
            raise ValueError(f"No image files found in directory {media_path}")
        ts = np.arange(len(files), dtype=np.float64) / max(sample_fps, 1e-3)
        idx = indices(ts, len(files))
        return [Image.open(files[i]).convert("RGB") for i in idx], ts[idx]

    if media_path.suffix.lower() == ".npz":
        with np.load(media_path, allow_pickle=False) as z:
            arr = np.asarray(z["images"])
            ts = (
                np.asarray(z["timestamps_s"], dtype=np.float64)
                if "timestamps_s" in z
                else np.arange(len(arr), dtype=np.float64) / max(sample_fps, 1e-3)
            )
        idx = indices(ts, len(arr))
        return [Image.fromarray(arr[i].astype(np.uint8)).convert("RGB") for i in idx], ts[idx]

    # Video file (.mp4, .avi, .mov, .mkv) via PyAV
    import av

    imgs: list[Image.Image] = []
    timestamps: list[float] = []
    step_s = 1.0 / max(sample_fps, 0.05)
    next_t = t_range_s[0] if t_range_s is not None else 0.0
    start_t, end_t = left_edge(np.asarray(t_range_s, dtype=float)) if t_range_s is not None else (0., float("inf"))

    with av.open(str(media_path)) as container:
        stream = container.streams.video[0]
        fallback_fps = float(stream.average_rate) if stream.average_rate else 30.0
        for f_idx, frame in enumerate(container.decode(stream)):
            t_sec = float(frame.time) if frame.time is not None else (f_idx / fallback_fps)
            if t_sec < start_t:
                continue
            if t_sec >= end_t:
                break
            if t_sec + 1e-5 >= next_t:
                imgs.append(frame.to_image().convert("RGB"))
                timestamps.append(t_sec)
                next_t = t_sec + step_s
                if len(imgs) >= max_frames:
                    break

    if not imgs:
        raise ValueError(f"No video frames could be decoded from {media_path}")
    return imgs, np.asarray(timestamps, dtype=np.float64)


def _preprocess_pil_batch(
    imgs: list[Image.Image],
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    m = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    tensors = []
    for im in imgs:
        resized = im.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensors.append((arr - m) / s)
    return torch.from_numpy(np.stack(tensors, axis=0))


def encode_visual_with_siglip(
    media_path: str | Path,
    output_dir: str | Path,
    *,
    sample_fps: float = 2.0,
    align_to_bundle: str | Path | None = None,
    text_queries: list[str] | None = None,
    model_variant: str = "auto",
    max_frames: int = 600,
    sync_points_s: list[list[float]] | None = None,
    max_residual_s: float = 0.01,
    runtime: ModelRuntime | None = None,
) -> dict[str, Any]:
    """Extract time-stamped SigLIP2 visual embeddings (and optional zero-shot semantic curves) from video/images."""
    rt = runtime or get_runtime()
    src_p = Path(media_path).expanduser().resolve()
    out_p = Path(output_dir).expanduser().resolve()
    if out_p.exists() and any(out_p.iterdir()):
        raise FileExistsError("Choose a new or empty output_dir for the visual bundle.")
    out_p.mkdir(parents=True, exist_ok=True)

    clock = fit_clock(sync_points_s, max_residual_s)
    neural_window_times: np.ndarray | None = None
    paired_ids = {}
    t_range: tuple[float, float] | None = None
    if align_to_bundle is not None:
        bdir = Path(align_to_bundle).expanduser().resolve()
        neural_manifest = read_manifest(bdir)
        if neural_manifest.get("clock_source") == "trial_order":
            raise ValueError("Independent trials need window_times_s to align visual data.")
        with np.load(bundle_file(bdir, neural_manifest, "tokens_and_side.npz"), allow_pickle=False) as tz:
            neural_window_times = intervals(tz["window_times_s"])
            n = len(neural_window_times)
            if neural_manifest.get("n_windows", n) != n:
                raise ValueError("Manifest and bundle window counts differ.")
            if "window_trial_id" in tz:
                ids = _identifiers(tz, "window_trial_id", (n,), unique=False)
                if len(np.unique(ids)) == n:
                    paired_ids["trial_id"] = ids
            if not paired_ids and len(np.unique(neural_window_times, axis=0)) != n:
                raise ValueError("Repeated clocks require a unique trial_id for each window.")
        t_range = tuple(clock.inverse([neural_window_times[:, 0].min(), neural_window_times[:, 1].max()]))

    t0 = time.time()
    imgs, source_ts = _extract_frames(src_p, sample_fps=sample_fps, t_range_s=t_range, max_frames=max_frames)

    if source_ts.shape != (len(imgs),) or not np.isfinite(source_ts).all() or (np.diff(source_ts) <= 0).any():
        raise ValueError("Expected a strictly increasing finite timestamp per image.")
    frame_ts = clock.map(source_ts)
    # Videos stop decoding at the cap. Image sequences instead subsample the whole interval.
    video_limit = not src_p.is_dir() and src_p.suffix.lower() != ".npz" and len(imgs) == max_frames
    warnings = []
    if video_limit:
        warnings.append(f"Video decoding stopped at max_frames={max_frames}. The last sampled frame was at "
                        f"{source_ts[-1]:g} s on the source clock. Later frames were not checked. "
                        "Increase max_frames or reduce sample_fps for longer coverage.")

    with rt.lock:
        siglip = rt.get_siglip(variant=model_variant)
        emb_batches: list[np.ndarray] = []
        batch_sz = 32 if siglip.device.startswith("cuda") else 8
        with torch.no_grad():
            for i in range(0, len(imgs), batch_sz):
                x_img = _preprocess_pil_batch(
                    imgs[i : i + batch_sz], siglip.image_size, siglip.mean, siglip.std
                ).to(siglip.device)
                vf = siglip.model.encode_image(x_img, normalize=True)
                emb_batches.append(vf.detach().float().cpu().numpy())
            frame_embs = np.concatenate(emb_batches, axis=0)

            query_probs: np.ndarray | None = None
            if text_queries:
                if hasattr(siglip.tokenizer, "batch_encode_plus") or hasattr(siglip.tokenizer, "is_fast"):
                    tok_out = siglip.tokenizer(
                        text_queries,
                        padding="max_length",
                        max_length=siglip.context_length,
                        truncation=True,
                    )
                    txt_ids = torch.as_tensor(tok_out["input_ids"], dtype=torch.long, device=siglip.device)
                else:
                    txt_ids = siglip.tokenizer(text_queries).to(siglip.device)
                tf = siglip.model.encode_text(txt_ids, normalize=True).detach().float()
                vf_t = torch.from_numpy(frame_embs).to(tf.device)
                scale = siglip.model.logit_scale.exp().float()
                bias = siglip.model.logit_bias.float() if getattr(siglip.model, "logit_bias", None) is not None else 0.0
                logits = vf_t @ tf.T * scale + bias
                query_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

    np.save(out_p / "frame_embeddings.npy", frame_embs)
    np.save(out_p / "frame_timestamps_s.npy", frame_ts)
    saved_files = ["visual_manifest.json", "frame_embeddings.npy", "frame_timestamps_s.npy"]

    aligned_summary: dict[str, Any] | None = None
    paired_npz_path = None
    if neural_window_times is not None:
        win_vis, win_cnts = pool_samples(frame_embs, frame_ts, neural_window_times)
        win_vis_norm = (win_vis / (np.linalg.norm(win_vis, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)
        np.save(out_p / "window_visual_embeddings.npy", win_vis_norm)
        np.save(out_p / "window_times_s.npy", neural_window_times)
        paired_npz_path = save_result(out_p / "window_visual_embeddings.npz", targets=win_vis_norm,
                                      window_times_s=neural_window_times, sample_counts=win_cnts, **paired_ids)
        saved_files.extend(["window_visual_embeddings.npy", "window_times_s.npy", "window_visual_embeddings.npz"])
        aligned_summary = {
            "aligned_bundle": str(Path(align_to_bundle).expanduser().resolve()),
            "n_windows": int(len(neural_window_times)),
            "min_frames_per_window": int(win_cnts.min()),
            "windows_without_frames": int((win_cnts == 0).sum()),
            "mean_frames_per_window": round(float(win_cnts.mean()), 2),
        }
        if query_probs is not None:
            win_qp, _ = pool_samples(query_probs, frame_ts, neural_window_times)
            np.save(out_p / "window_query_probs.npy", win_qp.astype(np.float32))
            saved_files.append("window_query_probs.npy")

    query_summary: dict[str, Any] | None = None
    if query_probs is not None and text_queries:
        np.save(out_p / "frame_query_probs.npy", query_probs)
        saved_files.append("frame_query_probs.npy")
        query_summary = {}
        for qi, qtxt in enumerate(text_queries):
            peak_i = int(np.argmax(query_probs[:, qi]))
            query_summary[qtxt] = {
                "mean_score": round(float(query_probs[:, qi].mean()), 4),
                "max_score": round(float(query_probs[peak_i, qi]), 4),
                "peak_timestamp_s": round(float(frame_ts[peak_i]), 3),
            }

    # Frame-to-frame visual change speed
    frame_shifts = (
        1.0 - np.sum(frame_embs[1:] * frame_embs[:-1], axis=-1) if len(frame_embs) > 1 else np.zeros(1, dtype=np.float32)
    )

    fig_path = out_p / "visual_timeline.png"
    _render_visual_figure(fig_path, imgs, frame_ts, frame_shifts, text_queries, query_probs)
    saved_files.append("visual_timeline.png")

    manifest = {
        "bundle_type": "brainmu_visual_siglip_bundle_v1",
        "source_media": str(src_p),
        "clock": clock.summary(source_ts),
        "siglip_variant": siglip.variant,
        "device_used": siglip.device,
        "embed_dim": int(frame_embs.shape[1]),
        "n_frames": len(imgs),
        "sample_fps": sample_fps,
        "max_frames": max_frames,
        "video_limit_reached": video_limit,
        "requested_source_range_s": list(map(float, t_range)) if t_range is not None else None,
        "source_frame_span_s": [float(source_ts[0]), float(source_ts[-1])],
        "time_span_s": [round(float(frame_ts[0]), 3), round(float(frame_ts[-1]), 3)],
        "warnings": warnings,
        "text_queries": text_queries or [],
        "aligned_summary": aligned_summary,
        "query_summary": query_summary,
        "files": saved_files,
        "encode_seconds": round(time.time() - t0, 2),
    }
    (out_p / "visual_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "warnings": warnings,
        "visual_bundle_dir": str(out_p),
        "paired_npz_path": paired_npz_path,
        "manifest": manifest,
        "timeline_figure_path": str(fig_path),
    }


def _render_visual_figure(
    fig_path: Path,
    imgs: list[Image.Image],
    frame_ts: np.ndarray,
    frame_shifts: np.ndarray,
    text_queries: list[str] | None,
    query_probs: np.ndarray | None,
) -> None:
    n_strip = min(6, len(imgs))
    pick_idx = np.linspace(0, len(imgs) - 1, n_strip, dtype=int)
    fig = plt.figure(figsize=(14, 5.2), dpi=140)
    gs = fig.add_gridspec(2, n_strip, height_ratios=[1.0, 1.25])
    for k, idx in enumerate(pick_idx):
        ax_im = fig.add_subplot(gs[0, k])
        thumb = imgs[idx].copy()
        thumb.thumbnail((240, 240))
        ax_im.imshow(thumb)
        ax_im.set_title(f"t = {frame_ts[idx]:.2f}s", fontsize=9)
        ax_im.axis("off")

    ax_bot = fig.add_subplot(gs[1, :])
    if query_probs is not None and text_queries:
        for qi, qtxt in enumerate(text_queries):
            ax_bot.plot(frame_ts, query_probs[:, qi], marker=".", lw=1.4, label=f"Q{qi} ({qtxt[:24]})" if qtxt.isascii() else f"Q{qi}")
        ax_bot.set_ylabel("SigLIP Sigmoid Match Score")
        ax_bot.set_title("Zero-Shot Visual Semantic Timeline")
        ax_bot.legend(loc="upper right", fontsize=8, ncol=min(3, len(text_queries)))
    else:
        if len(frame_ts) > 1:
            ax_bot.plot(frame_ts[1:], frame_shifts, color="#2b6cb0", marker=".", lw=1.3)
        ax_bot.set_ylabel("1 - Cosine Sim (adj frames)")
        ax_bot.set_title("SigLIP Visual Scene Change Dynamics")
    ax_bot.set_xlabel("Timestamp (s)")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
