"""Reference geometry from explicit feature columns and direct pairwise distances."""
import json
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from test_combinations import recorded

from brainmu_mcp.analysis.readouts import compare_neural_representations as compare
from brainmu_mcp.analysis.relations import relate_neural_representations as relate
from brainmu_mcp.representations.selection import select_neural_tokens as select


def check_geometry(report, features):
    assert report["n_observations"] == len(features["codevec"])
    pairs = {(p["left"], p["right"]): p for p in report["pairs"]}
    assert set(pairs) == set(combinations(features, 2))
    for (left, right), pair in pairs.items():
        x, y = features[left], features[right]
        a, b = x - x.mean(0), y - y.mean(0)
        cka = np.linalg.norm(a.T @ b)**2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b))
        rsa = spearmanr(pdist(x, "sqeuclidean"), pdist(y, "sqeuclidean")).statistic
        assert pair["linear_cka"] == pytest.approx(cka, abs=1e-12)
        assert pair["rsa_spearman"] == pytest.approx(rsa, abs=1e-12)


@pytest.mark.parametrize("archive", [False, True])
def test_geometry_from_bundle_selection_and_saved_features(tmp_path, archive):
    signal, stats, motion, _ = recorded(tmp_path, archive)
    side = "segment_stats" if archive else "side_info"
    path = tmp_path / "tokens_and_side.npz"
    with np.load(path) as z:
        data = dict(z)
    if not archive:
        data["window_row_valid"][4, 0, 1] = False
        np.savez(path, **data)
        stats[4, [1, 3]] = np.nan
    # All windows have three tokens. Integer counts preserve exact distance ties
    # and the two codebooks have separate columns even when the numbers match.
    ids = np.eye(4)[data["ids_flat"].reshape(16, 3, 2)].sum(1).reshape(16, 8)
    paired = {"motion": tmp_path / "paired.npz"}
    selected, saved = tmp_path / "selection.npz", tmp_path / "readout.npz"
    rows = np.arange(2, 16)
    select(tmp_path, selected, trial_ids=rows.astype(str).tolist(), representation=[side, "codevec"])
    compare(selection_npz_path=selected, targets_npz_path=tmp_path / "outcome.npz", task_type="regression",
            representations=["ids", "codevec", side, "motion"], paired_npz_paths=paired,
            output_npz_path=saved, export_features=True)
    for source in (tmp_path, selected, saved):
        keep = slice(None) if source == tmp_path else rows
        blocks = {"ids": ids[keep], "codevec": signal[keep]}
        for name, x in ((side, stats[keep]), ("motion", motion[keep])):
            blocks[name] = np.nan_to_num((x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0))
        joint = np.column_stack([x / np.sqrt(x.var(0).sum()) for x in blocks.values()])
        features = {**blocks, "+".join(blocks): joint}
        report = relate(source, list(features), None if source == saved else paired)
        check_geometry(report, features)
        assert report["missing_cells"][side] == (0 if archive else 2)
    assert report["n_training_only"] == 6
    # The original trial table also covers rows outside the saved selection.
    expected = {"codevec": signal[rows], "other": blocks["motion"]}
    report = relate(saved, list(expected), {"other": paired["motion"]})
    check_geometry(report, expected)
    # A new measurement can use the saved observation IDs in any order.
    with np.load(saved) as z:
        keys = z["observation_id"]
    other = tmp_path / "other.npz"
    np.savez(other, observation_id=keys[::-1], targets=motion[rows][::-1])
    path.unlink()
    report = relate(saved, ["codevec", "other"], {"other": other}, feature_window="mean")
    check_geometry(report, expected)
    assert "scope" not in report["pairs"][0]
    second = tmp_path / "second.npz"
    compare(features_npz_path=saved, representations=["motion", "codevec"], output_npz_path=second,
            export_features=True)
    for source in (saved, second):
        pair = relate(source, ["motion", "other"], {"other": other})["pairs"][0]
        assert "Paired measurements only" in pair["scope"]
        assert pair["linear_cka"] == pytest.approx(1.)
    np.savez(other, observation_id=np.repeat(keys[:1], len(rows)), targets=motion[rows])
    with pytest.raises(ValueError, match="observation_id"):
        relate(saved, ["codevec", "other"], {"other": other})


def test_different_window_sizes_use_token_frequencies_and_means(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(n_windows=4, total_tokens=8, entry="human/eeg")))
    np.savez(tmp_path / "tokens_and_side.npz", window_times_s=[[0, 1], [1, 3], [3, 4], [4, 8]],
             window_token_offsets=[0, 1, 3, 4, 8], coordinates_flat=[[0, i] for i in (0, 0, 1, 0, 0, 1, 2, 3)],
             ids_flat=np.array([0, 0, 1, 1, 1, 1, 0, 1])[:, None])
    np.save(tmp_path / "codevec_flat.npy", np.array([3, 1, 7, 0, 3, 3, 2, 1])[:, None])
    expected = dict(ids=np.array([[1, 0], [.5, .5], [0, 1], [.25, .75]]),
                    codevec=np.array([[3], [4], [0], [2.25]]))
    check_geometry(relate(tmp_path, list(expected)), expected)


def test_geometry_is_invariant_to_large_constant_offsets(tmp_path):
    signal, _, _, _ = recorded(tmp_path, False)
    # Use integer-valued vectors so the shift itself loses no precision.
    x = np.round(signal * 100)
    path = tmp_path / "codevec_flat.npy"
    np.save(path, x.repeat(3, axis=0))
    before = relate(tmp_path, ["codevec", "ids"])["pairs"][0]
    np.save(path, (x + 1e10).repeat(3, axis=0))
    after = relate(tmp_path, ["codevec", "ids"])["pairs"][0]
    for metric in ("linear_cka", "rsa_spearman"):
        assert after[metric] == pytest.approx(before[metric], abs=1e-12)


def test_constant_measurements_and_equidistant_rows(tmp_path):
    recorded(tmp_path, False)
    path = tmp_path / "fixed.npz"
    args = tmp_path, ["codevec", "fixed"], {"fixed": path}
    np.savez(path, trial_id=np.arange(16), targets=np.ones(16))
    with pytest.raises(ValueError, match="variation"):
        relate(*args)
    np.savez(path, trial_id=np.arange(16), targets=np.eye(16))
    pair, = relate(*args)["pairs"]
    assert 0 < pair["linear_cka"] < 1
    assert pair["rsa_spearman"] is None
    assert pair["debiased_linear_cka"] is None


def test_reject_inconsistent_inputs(tmp_path):
    recorded(tmp_path, True)
    with pytest.raises(ValueError, match="distinct"):
        relate(tmp_path, ["ids+codevec", "codevec+ids"])
    with pytest.raises(ValueError):
        relate(tmp_path, ["segment_mean", "window_log_scale"])
    with pytest.raises(ValueError, match="feature_window"):
        relate(tmp_path, ["ids", "codevec"], feature_window="mean")
    path = tmp_path / "other.npz"
    np.savez(path, targets=np.arange(16), trial_id=np.arange(16),
             window_times_s=np.column_stack((np.arange(16), np.arange(16) + 1.)) + .01)
    with pytest.raises(ValueError, match="mismatch"):
        relate(tmp_path, ["ids", "gaze"], {"gaze": path})
    select(tmp_path, tmp_path / "short.npz", trial_ids=["0", "1", "2"], representation="codevec")
    with pytest.raises(ValueError, match="four"):
        relate(tmp_path / "short.npz", ["codevec", "ids"])


def test_time_subset_reuses_full_measurement_tables(tmp_path):
    signal, _, motion, outcome = recorded(tmp_path, False)
    source = tmp_path / "tokens_and_side.npz"
    with np.load(source) as z:
        data = dict(z)
    del data["window_trial_id"]
    np.savez(source, **data)
    selected = tmp_path / "selection.npz"
    select(tmp_path, selected, time_range_s=[2., 14.], representation="codevec")
    times = data["window_times_s"]
    table = tmp_path / "full.npz"
    other = tmp_path / "motion.npz"
    readout = tmp_path / "saved.npz"
    rows = slice(2, 14)
    np.savez(table, targets=outcome[::-1], groups=np.arange(16)[::-1] // 2, window_times_s=times[::-1])
    np.savez(other, targets=motion, window_times_s=times)
    compare(selection_npz_path=selected, targets_npz_path=table, task_type="regression",
            representations=["codevec"], output_npz_path=readout, export_features=True)
    with np.load(readout) as z:
        np.testing.assert_array_equal(z["targets"], outcome[rows])
        np.testing.assert_array_equal(z["groups"], np.arange(16)[rows] // 2)
    x = motion[rows]
    for path in (selected, readout):
        report = relate(path, ["codevec", "motion"], {"motion": other})
        check_geometry(report, {"codevec": signal[rows], "motion": (x - x.mean(0)) / x.std(0)})
    for replacement in (times[3], times[2] + .001):
        bad = times.copy()
        bad[2] = replacement
        np.savez(other, targets=motion, window_times_s=bad)
        with pytest.raises(ValueError, match="exactly once"):
            relate(selected, ["codevec", "motion"], {"motion": other})


def test_high_dimensional_random_features_have_low_corrected_similarity(tmp_path):
    n = 100
    rng = np.random.default_rng(843)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(n_windows=n, representations_saved=["encoder_features", "decoder_features"])))
    np.savez(tmp_path / "tokens_and_side.npz", window_times_s=np.arange(n)[:, None] + [0, 1],
             window_token_offsets=np.arange(n+1), coordinates_flat=np.zeros((n, 2), int))
    x, y = rng.normal(size=(2, n, 1024))
    np.save(tmp_path / "encoder_features_flat.npy", x)
    np.save(tmp_path / "decoder_features_flat.npy", y)
    pair, = relate(tmp_path, ["encoder_features", "decoder_features"])["pairs"]

    def hsic(a, b):
        left, right = a @ a.T, b @ b.T
        np.fill_diagonal(left, 0)
        np.fill_diagonal(right, 0)
        return ((left * right).sum() + left.sum() * right.sum() / ((n - 1) * (n - 2))
                - 2 * left.sum(0) @ right.sum(0) / (n - 2))

    expected = hsic(x, y) / np.sqrt(hsic(x, x)*hsic(y, y))
    assert pair["linear_cka"] > .85
    assert abs(expected) < .05
    assert pair["debiased_linear_cka"] == pytest.approx(expected, abs=1e-12)
