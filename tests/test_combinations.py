"""Check the scientific meaning of joint readouts independently of the kernel implementation."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from brainmu_mcp.analysis.readouts import compare_neural_representations as compare
from brainmu_mcp.analysis.readouts import ridge
from brainmu_mcp.representations.selection import select_neural_tokens as select


def recorded(tmp_path, archive):
    n = 16
    rng = np.random.default_rng(410)
    times = np.column_stack([np.arange(n), np.arange(n) + 1.])
    keys = np.arange(n).astype(str)
    offsets = 3 * np.arange(n + 1)
    source = dict(window_trial_id=keys, window_times_s=times, window_token_offsets=offsets,
                  token_times_s_flat=np.repeat(times, 3, axis=0),
                  coordinates_flat=np.tile([[0, 0], [0, 1], [0, 2]], (n, 1)),
                  block_token_offsets=np.stack([offsets[:-1], offsets[1:]], axis=1),
                  ids_flat=rng.integers(0, 4, (n * 3, 2)))
    meta = dict(bundle_type="brainmu_neural_bundle_v1", n_windows=n, blocks_per_window=1, total_tokens=3 * n, entry="human/eeg",
                n_rows=2, row_labels=["a", "b"], clock_source="timestamps_s",
                representations_saved=["ids", "codevec"])
    signal = rng.normal(size=(n * 3, 3))
    np.save(tmp_path / "codevec_flat.npy", signal)
    if archive:
        meta.update(n_segments=n * 2, bundle_type="brainrosetta_tokens_v1")
        means = rng.normal(size=(n, 2, 2))
        scales = rng.random(size=(n, 2, 2))
        valid = np.ones((n, 2, 2), bool)
        valid[::3, 0, 1] = False
        source.update(segment_times_s=times.repeat(2, axis=0),
                      segment_indices_flat=(np.arange(n)[:, None] * 2 + [0, 0, 1]).ravel(),
                      segment_mean=means.reshape(-1, 2), segment_scale=scales.reshape(-1, 2),
                      segment_channel_valid=valid.reshape(-1, 2))
        stats = np.column_stack([np.nanmean(np.where(valid, x, np.nan), axis=1)
                                 for x in (means, np.log1p(scales))])
    else:
        stats = rng.normal(size=(n, 4))
        stats[:, 2:] = np.abs(stats[:, 2:])
        source.update(window_side_summary=stats, window_row_valid=np.ones((n, 1, 2), bool))
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    np.savez(tmp_path / "tokens_and_side.npz", **source)
    labels, paired = rng.normal(size=n), rng.normal(size=(n, 2))
    fold = np.where(np.arange(n) < 8, -1, 7)
    np.savez(tmp_path / "paired.npz", trial_id=keys, targets=paired, window_times_s=times)
    np.savez(tmp_path / "outcome.npz", trial_id=keys, targets=labels, fold=fold, window_times_s=times)
    return signal.reshape(n, 3, -1).mean(axis=1), stats, paired, labels


@pytest.mark.parametrize("archive", [False, True])
def test_selection_and_pairing_match_explicit_design(tmp_path, archive):
    signal, stats, paired, y = recorded(tmp_path, archive)
    side = "segment_stats" if archive else "side_info"
    joint = "codevec+" + side + "+motion"
    args = dict(targets_npz_path=tmp_path / "outcome.npz", task_type="regression",
                representations=["motion", side, "ids+" + side, joint],
                paired_npz_paths={"motion": tmp_path / "paired.npz"}, layouts=["mean"])
    for method in ("bundle", "selection", "subset"):
        path = tmp_path / (method + ".npz")
        rows = np.arange(2 if method == "subset" else 0, 16)
        if method == "bundle":
            source = dict(bundle_dir=tmp_path)
        else:
            tokens = tmp_path / (method + "-tokens.npz")
            select(tmp_path, tokens, trial_ids=rows.astype(str).tolist(), representation=[side, "codevec"])
            source = dict(selection_npz_path=tokens)
        report = compare(**source, **args, output_npz_path=path)
        assert report["n_test"] == 8
        train, test = rows[rows < 8], rows[rows >= 8]
        design = []
        for i, x in enumerate((signal, stats, paired)):
            values = x - x[train].mean(0)
            if i:
                values /= values[train].std(0)
            design.append(values / np.sqrt(3 * values[train].var(0).sum()))
        x = np.column_stack(design)
        pred = Ridge().fit(x[train], y[train]).predict(x[test])
        with np.load(path) as z:
            np.testing.assert_array_equal(z["trial_id"], rows.astype(str))
            np.testing.assert_array_equal(z["fold_train"][0], rows < 8)
            np.testing.assert_allclose(z[joint + "_mean"][-8:], pred, atol=1e-12)
            assert np.isnan(z[joint + "_mean"][:-8]).all()


def test_no_training_on_the_same_context_or_wrong_clock(tmp_path):
    recorded(tmp_path, True)
    path = tmp_path / "tokens_and_side.npz"
    with np.load(path) as z:
        data = dict(z)
    data["segment_indices_flat"][7 * 3] = 16
    np.savez(path, **data)
    args = dict(bundle_dir=tmp_path, targets_npz_path=tmp_path / "outcome.npz", task_type="regression")
    report = compare(**args, representations=["codevec", "segment_scale", "codevec+segment_log_scale",
                                               "segment_mean+segment_scale", "codevec+segment_mean+segment_log_scale"])
    assert report["cv"]["folds"][0]["shared_context_purged"] == 1
    assert report["cv"]["folds"][0]["train"] == 7
    pair = tmp_path / "paired.npz"
    np.savez(pair, trial_id=data["window_trial_id"], targets=np.arange(16),
             window_times_s=data["window_times_s"] + 1)
    with pytest.raises(ValueError, match="mismatch"):
        compare(**args, representations=["motion+ids"], paired_npz_paths={"motion": pair})
    with pytest.raises(ValueError, match="separate files"):
        compare(**args, representations=["motion+ids"], paired_npz_paths={"motion": args["targets_npz_path"]})
    with pytest.raises(ValueError, match="both"):
        compare(**args, representations=["segment_mean+segment_stats"])
    with pytest.raises(ValueError, match="one input"):
        compare(**args, selection_npz_path=path)
    select(tmp_path, tmp_path / "ids.npz")
    with pytest.raises(ValueError, match="segment_stats"):
        compare(selection_npz_path=tmp_path / "ids.npz", targets_npz_path=args["targets_npz_path"],
                task_type="regression", representations=["segment_mean"])


def test_short_queries_do_not_hide_overlapping_source_windows(tmp_path):
    recorded(tmp_path, False)
    path = tmp_path / "tokens_and_side.npz"
    with np.load(path) as z:
        data = dict(z)
    data["window_times_s"][7, 1] = 8.1
    np.savez(path, **data)
    trial_table, selected = tmp_path / "queries.npz", tmp_path / "selection.npz"
    onset = np.arange(16) + .2
    np.savez(trial_table, trial_id=data["window_trial_id"], onset_s=onset, duration_s=np.full(16, .3))
    select(tmp_path, selected, trials_npz_path=trial_table, representation="side_info")
    targets = tmp_path / "query_labels.npz"
    np.savez(targets, trial_id=data["window_trial_id"], targets=onset,
             window_times_s=np.column_stack([onset, onset + .3]), fold=np.repeat([-1, 0], 8))
    report = compare(selection_npz_path=selected, targets_npz_path=targets, task_type="regression",
                     representations=["ids+side_info"])
    assert report["cv"]["folds"][0]["shared_context_purged"] == 1


def test_paired_rows_need_recording_identity_on_repeated_clocks(tmp_path):
    recorded(tmp_path, False)
    path = tmp_path / "tokens_and_side.npz"
    with np.load(path) as z:
        source = dict(z)
    times = source["window_times_s"]
    times[8:] = times[:8]
    np.savez(path, **source)
    recordings = np.repeat(["A", "B"], 8)
    targets = tmp_path / "outcome.npz"
    np.savez(targets, targets=np.arange(16), window_times_s=times, recording_ids=recordings)
    pair = tmp_path / "predictors.npz"
    for extra in ({}, dict(recording_ids=recordings[::-1])):
        np.savez(pair, targets=np.sin(np.arange(16)), window_times_s=times, **extra)
        with pytest.raises(ValueError, match="recording_ids"):
            compare(tmp_path, targets, "regression", representations=["motion+ids"], paired_npz_paths={"motion": pair})


def test_split_shards_keep_their_identifiers_and_follow_the_physical_clock():
    from brainmu_mcp.analysis.window_cv import make_window_cv

    order = np.r_[8:12, 0:8]
    times = np.column_stack([order, order + 1.])
    fold = np.where(order < 8, -1, 0)
    cv = make_window_cv(times, fold=fold)
    np.testing.assert_array_equal(order[cv.records[0]], np.arange(12))
    np.testing.assert_array_equal(order[cv.splits[0][1]], np.arange(8, 12))
    for i, (_, test) in enumerate(make_window_cv(times).splits):
        np.testing.assert_array_equal(order[test], np.arange(3 * i, 3 * i + 3))


@pytest.mark.parametrize("archive", [False, True])
def test_saved_components_match_predictions_and_allow_new_combinations(tmp_path, archive):
    recorded(tmp_path, archive)
    side = "segment_stats" if archive else "side_info"
    part = "segment_log_scale" if archive else "window_log_scale"
    names = ["motion", "ids", "codevec+" + side + "+motion"]
    original = tmp_path / "original.npz"
    replay = tmp_path / "replay.npz"
    first = compare(bundle_dir=tmp_path, targets_npz_path=tmp_path / "outcome.npz", task_type="regression",
                    paired_npz_paths={"motion": tmp_path / "paired.npz"}, representations=names, alpha=2.,
                    baseline="motion", export_features=True, output_npz_path=original)
    with patch("brainmu_mcp.analysis.readouts.ridge", wraps=ridge) as fit:
        result = compare(features_npz_path=first["features_npz_path"], representations=names + [part + "+motion"],
                         baseline="motion", output_npz_path=replay, export_features=True)
        # One held-out fold, one new expression. The three saved predictions need no fit.
        assert fit.call_count == 1
        again = compare(features_npz_path=replay, representations=["motion"], baseline=part + "+motion")
        assert fit.call_count == 1
    assert [r["prediction_source"] for r in result["scores"]] == ["saved"] * 3 + ["fit"]
    assert {r["representation"] for r in again["scores"]} == {part + "+motion", "motion"}
    assert all(r["prediction_source"] == "saved" for r in again["scores"])
    for old, new in zip(first["scores"], result["scores"]):
        assert new == {**old, "prediction_source": "saved"}
    assert first["alpha"] == result["alpha"] == 2.
    for key in ("folds_sha256", "target_sha256", "rows_sha256"):
        assert first[key] == result[key]
    with np.load(original) as a, np.load(replay) as b:
        for key in ["fold", "fold_train", "observation_id"] + [r["prediction_key"] for r in first["scores"]]:
            np.testing.assert_array_equal(a[key], b[key])
        assert np.all(b["fold"][8:] == 7)
        new = result["scores"][-1]
        assert new["minus_baseline"]["mae"] == new["mae"] - first["scores"][0]["mae"]
        motion = next(r for r in again["scores"] if r["representation"] == "motion")
        assert motion["minus_baseline"]["mae"] == -new["minus_baseline"]["mae"]
        assert json.loads(b["readout_json"].item())["scores"] == result["scores"]


@pytest.mark.parametrize("export", [False, True])
def test_readout_inventory_needs_no_model_or_bundle(tmp_path, export):
    recorded(tmp_path, False)
    path = tmp_path / "original.npz"
    first = compare(tmp_path, tmp_path / "outcome.npz", "regression", representations=["codevec", "side_info"],
                    layouts=["mean"], export_features=export, output_npz_path=path)
    (tmp_path / "tokens_and_side.npz").unlink()
    with patch("brainmu_mcp.analysis.readouts.ridge", side_effect=AssertionError("unexpected fit")):
        summary = compare(features_npz_path=path)
    assert (summary["status"], summary["n_observations"], summary["n_test"]) == ("ok", 16, 8)
    components, = summary["windows"].values()
    expected = {"codevec", "side_info", "window_mean", "window_log_scale"} if export else set()
    assert set(components) == expected
    assert all(r["prediction_source"] == "saved" for r in summary["scores"])
    assert {r["prediction_key"]: r["pearson_r"] for r in summary["scores"]} == {
        r["prediction_key"]: r["pearson_r"] for r in first["scores"]
    }


def test_saved_prediction_matches_layout_outcome_and_alpha(tmp_path):
    _, _, _, y = recorded(tmp_path, False)
    path, replay = tmp_path / "original.npz", tmp_path / "replay.npz"
    compare(tmp_path, tmp_path / "outcome.npz", "regression", representations=["codevec"],
            layouts=["mean", "grid"], export_features=True, output_npz_path=path)
    args = dict(features_npz_path=path, representations=["codevec"])
    result = compare(**args, output_npz_path=replay)
    assert result["scores"][0]["prediction_source"] == "saved"
    with np.load(path) as original, np.load(replay) as out:
        pred = original["codevec_mean"]
        assert not np.allclose(pred[8:], original["codevec_grid"][8:])
        np.testing.assert_array_equal(out["codevec_mean"], pred)
        target = tmp_path / "changed.npz"
        np.savez(target, observation_id=original["observation_id"][::-1], targets=-y[::-1])
    for name, changes in (("alpha", {"alpha": 15.}), ("target", {"targets_npz_path": target})):
        output = tmp_path / f"{name}.npz"
        result = compare(**args, **changes, output_npz_path=output)
        assert result["scores"][0]["prediction_source"] == "fit"
        with np.load(output) as out:
            assert not np.allclose(out["codevec_mean"][8:], pred[8:])
            if name == "target":
                np.testing.assert_allclose(out["codevec_mean"], -pred)


def test_changed_or_unverified_arrays_never_reuse_predictions(tmp_path):
    recorded(tmp_path, False)
    path = tmp_path / "original.npz"
    compare(tmp_path, tmp_path / "outcome.npz", "regression", representations=["codevec"],
            export_features=True, output_npz_path=path)
    with np.load(path) as z:
        saved = dict(z)
    legacy = tmp_path / "legacy.npz"
    info = json.loads(saved["feature_info_json"].item())
    del info["ridge_v1"]
    np.savez(legacy, **{**saved, "feature_info_json": json.dumps(info)})
    result = compare(features_npz_path=legacy, representations=["codevec"])
    assert result["scores"][0]["prediction_source"] == "fit"

    for key in ("X_codevec", "codevec_mean"):
        edited = saved[key].copy()
        edited.flat[-1] += 1.
        changed = tmp_path / f"changed-{key}.npz"
        np.savez(changed, **{**saved, key: edited})
        with pytest.raises(ValueError, match="changed for codevec"):
            compare(features_npz_path=changed, representations=["codevec"])


def test_reuse_keeps_session_identity_and_fold_ids(tmp_path):
    recorded(tmp_path, True)
    meta = tmp_path / "manifest.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "session_id": "day2"}))
    path = tmp_path / "original.npz"
    compare(bundle_dir=tmp_path, targets_npz_path=tmp_path / "outcome.npz", task_type="regression",
            representations=["segment_mean", "segment_log_scale"], export_features=True, output_npz_path=path)
    result = compare(features_npz_path=path, representations=["segment_stats"])
    assert result["cv"]["folds"][0]["fold_id"] == 7
    with np.load(path) as z:
        saved = dict(z)
    assert saved["observation_id"][0] == "day2/0"
    saved["fold"][:] = -1
    np.savez(tmp_path / "changed.npz", **saved)
    with pytest.raises(ValueError, match="test membership"):
        compare(features_npz_path=tmp_path / "changed.npz", representations=["segment_mean"])
