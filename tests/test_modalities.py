"""Exercise the visual and sampled-data handoff without downloading model weights."""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from brainmu_mcp.analysis.trajectories import _pca_3d
from brainmu_mcp.analysis.trajectories import analyze_latent_trajectories as trajectories
from brainmu_mcp.braintoken.vision_siglip import encode_visual_with_siglip
from brainmu_mcp.representations.alignment import align_to_neural_windows


def bundle(root, times, ids=None, clock="window_times_s"):
    manifest = dict(entry="human/eeg", n_windows=len(times), clock_source=clock)
    (root / "manifest.json").write_text(json.dumps(manifest))
    extra = {} if ids is None else dict(window_trial_id=ids)
    np.savez(root / "tokens_and_side.npz", window_times_s=times, **extra)
    np.save(root / "window_prequant_mean.npy", np.eye(len(times)))


def runtime():
    model = SimpleNamespace(encode_image=lambda x, normalize: x[:, :, 0, 0])
    encoder = SimpleNamespace(model=model, variant="test", device="cpu", image_size=1,
                              mean=(0., 0., 0.), std=(1., 1., 1.))
    return SimpleNamespace(lock=nullcontext(), get_siglip=lambda variant: encoder)


def visual(root, colors, ts, *, align=True):
    np.savez(root / "frames.npz", images=colors[:, None, None, :], timestamps_s=ts)
    with patch("brainmu_mcp.braintoken.vision_siglip._render_visual_figure"):
        return encode_visual_with_siglip(root / "frames.npz", root / "visual",
                                         align_to_bundle=root if align else None, runtime=runtime())


def test_video_reports_frame_limit_without_decoding_the_rest(tmp_path):
    from PIL import Image

    def decode(stream):
        for t in [1., 1.5]:
            yield SimpleNamespace(time=t, to_image=lambda: Image.new("RGB", (1, 1), "red"))
        pytest.fail("Decoded past max_frames")

    container = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(average_rate=2)]), decode=decode)
    av = SimpleNamespace(open=lambda path: nullcontext(container))
    bundle(tmp_path, [[10., 11.], [11., 12.]])
    with patch.dict("sys.modules", av=av), patch("brainmu_mcp.braintoken.vision_siglip._render_visual_figure"):
        out = encode_visual_with_siglip(tmp_path / "video.mp4", tmp_path / "visual", align_to_bundle=tmp_path,
                                        max_frames=2, sync_points_s=[[1., 10.]], runtime=runtime())
    report = json.loads((tmp_path / "visual/visual_manifest.json").read_text())
    assert report["video_limit_reached"] and "max_frames=2" in out["warnings"][0]
    assert report["source_frame_span_s"] == [1., 1.5]
    assert report["time_span_s"] == [10., 10.5]
    assert report["requested_source_range_s"] == [1., 3.]
    assert report["aligned_summary"]["windows_without_frames"] == 1


def test_trajectory_pca_is_invariant_to_column_units():
    data = np.random.default_rng(23).normal(size=(24, 5))
    coords, variance = _pca_3d(data)
    converted, fractions = _pca_3d(data * [1., 1e-12, 1e-6, 1., 1.])
    np.testing.assert_allclose(converted @ converted.T, coords @ coords.T, atol=1e-12)
    assert variance == fractions


def test_aligned_files_feed_trajectories_without_conversion(tmp_path):
    t = np.arange(6)
    times, ids = np.column_stack((t, t + 1)), t + 10
    bundle(tmp_path, times, ids)
    colors = np.random.default_rng(2).integers(1, 255, (6, 3), dtype=np.uint8)
    expected = colors / np.linalg.norm(colors, axis=1, keepdims=True)
    np.save(tmp_path / "window_prequant_mean.npy", expected)
    result = visual(tmp_path, colors, t)
    path = Path(result["paired_npz_path"])
    assert path.name in result["manifest"]["files"]
    with np.load(path) as z:
        np.testing.assert_array_equal(z["trial_id"], ids)
        np.testing.assert_array_equal(z["window_times_s"], times)
        np.testing.assert_array_equal(z["targets"], np.load(path.with_suffix(".npy")))
        np.testing.assert_allclose(z["targets"], expected, atol=1e-7)
    samples = tmp_path / "samples.npz"
    np.savez(samples, timestamps_s=t + .5, values=expected)
    motion = align_to_neural_windows(tmp_path, samples, tmp_path / "motion.npz")
    paths = {"vision": str(path), "motion": motion["output_npz_path"]}
    with patch("brainmu_mcp.analysis.trajectories._render_trajectory_figure"):
        report = trajectories(tmp_path, tmp_path / "out", feature_tier="prequant", paired_npz_paths=paths)
    scores = report["cross_modal_rsa_and_procrustes"]
    assert {name: s["rsa_spearman_r"] for name, s in scores.items()} == {"vision": 1., "motion": 1.}


def test_empty_visual_windows_keep_their_rows(tmp_path):
    bundle(tmp_path, [[0, 1], [1, 2], [2, 3]])
    result = visual(tmp_path, np.eye(3, dtype=np.uint8), [0., .5, 2.])
    assert result["manifest"]["aligned_summary"]["windows_without_frames"] == 1
    path = result["paired_npz_path"]
    with np.load(path) as z:
        assert "trial_id" not in z
        np.testing.assert_array_equal(z["sample_counts"], [2, 0, 1])
        assert np.isnan(z["targets"][1]).all()
    with pytest.raises(ValueError, match="finite numeric targets"):
        trajectories(tmp_path, tmp_path / "out", feature_tier="prequant", paired_npz_paths={"vision": path})


def test_visual_pairing_requires_a_physical_clock_and_identifiable_rows(tmp_path):
    colors = np.eye(3, dtype=np.uint8)
    bundle(tmp_path, [[0, 1]] * 3)
    with pytest.raises(ValueError, match="trial_id"):
        visual(tmp_path, colors, [0., 1., 2.])
    bundle(tmp_path, [[0, 1], [1, 2], [2, 3]], [1, 2, 3], clock="trial_order")
    with pytest.raises(ValueError, match="Independent trials"):
        visual(tmp_path, colors, [0., 1., 2.])
    result = visual(tmp_path, colors, [0., 1., 2.], align=False)
    assert result["paired_npz_path"] is None
    assert not list((tmp_path / "visual").glob("*.npz"))


def test_trajectories_require_unambiguous_observations(tmp_path):
    t = np.arange(4)
    times = np.column_stack((t, t + 1))
    path = tmp_path / "gaze.npz"
    args = dict(bundle_dir=tmp_path, output_dir=tmp_path / "out", feature_tier="prequant",
                paired_npz_paths={"gaze": str(path)})
    bundle(tmp_path, times, t)
    with pytest.raises(ValueError, match="modalities_npz_path"):
        trajectories(**args, modalities_npz_path=path)
    for table, error in [
        (dict(targets=t), "trial_id"),
        (dict(targets=t, trial_id=t[::-1], window_times_s=times), "trial_id"),
        (dict(targets=t, trial_id=t, window_times_s=times + .1), "mismatch"),
        (dict(targets=t[:-1], window_times_s=times), "rows"),
        (dict(window_times_s=times), "targets"),
    ]:
        np.savez(path, **table)
        with pytest.raises(ValueError, match=error):
            trajectories(**args)
    for clock, windows in [("window_times_s", np.tile(times[:2], (2, 1))), ("trial_order", times)]:
        bundle(tmp_path, windows, t, clock)
        np.savez(path, targets=t, window_times_s=windows)
        with pytest.raises(ValueError, match="trial_id"):
            trajectories(**args)
        np.savez(path, targets=t, trial_id=t)
        with patch("brainmu_mcp.analysis.trajectories._render_trajectory_figure"):
            report = trajectories(**args)
        assert report["n_windows"] == 4
        assert report["cross_modal_rsa_and_procrustes"]["gaze"]["p_value"] is None


def test_scalar_distances_and_legacy_stream_identity(tmp_path):
    t = np.arange(4)
    times = np.column_stack((t, t + 1))
    values = np.array([1., 3., 8., 12.])
    bundle(tmp_path, times, t)
    np.save(tmp_path / "window_prequant_mean.npy", values[:, None])
    path = tmp_path / "streams.npz"
    streams = dict(modality_names=["speed", "constant"], stream_0=values, stream_1=np.ones(4))

    def run(**keys):
        np.savez(path, **streams, **keys)
        return trajectories(tmp_path, tmp_path / "out", feature_tier="prequant", modalities_npz_path=path)

    with pytest.raises(ValueError, match="trial_id"):
        run()
    with pytest.raises(ValueError, match="trial_id"):
        run(window_times_s=times, trial_id=t[::-1])
    report = run(window_times_s=times)
    with np.load(tmp_path / "out/trajectories_data.npz") as z:
        np.testing.assert_array_equal(z["neural_rdm"], np.abs(np.subtract.outer(values, values)))
    scores = report["cross_modal_rsa_and_procrustes"]
    assert scores["speed"]["rsa_spearman_r"] == 1
    assert scores["speed"]["p_value"] is not None
    assert scores["constant"]["rsa_spearman_r"] is None
    assert scores["constant"]["p_value"] is None

    report = run(trial_id=t, recording_ids=[1, 1, 2, 2])
    score = report["cross_modal_rsa_and_procrustes"]["speed"]
    assert score["rsa_spearman_r"] == 1
    assert score["p_value"] is score["time_shift_null_mean"] is None
    with np.load(tmp_path / "out/trajectories_data.npz") as z:
        assert "window_index" in z and "window_mid_s" not in z
