"""Small, model-independent references for clocks, shared patches and trial membership."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from brainmu_tokenizer_v2 import preprocess as pp
from brainmu_tokenizer_v2._vendor.data.registry import registry

from brainmu_mcp.braintoken.validator import validate_prepared_npz
from brainmu_mcp.braintoken.vision_siglip import _extract_frames
from brainmu_mcp.braintoken.windows import plan_windows
from brainmu_mcp.representations.alignment import align_to_neural_windows, fit_clock
from brainmu_mcp.representations.selection import select_neural_tokens
from brainmu_mcp.representations.spatial import observed_sensors, sensor_geometry, volume_geometry


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "result.npz"
        self.src = self.root / "source.npz"

    def bundle(self, times, coords, offsets, *, extra=None, **arrays):
        manifest = dict(entry="human/eeg", total_tokens=len(times), n_windows=len(offsets),
                        blocks_per_window=len(offsets[0]) - 1, grid_shape=[1, 2], patch_shape=[2, 1])
        manifest.update(extra or {})
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        np.savez(self.root / "tokens_and_side.npz", token_times_s_flat=times, coordinates_flat=coords,
                 ids_flat=np.arange(len(times))[:, None], block_token_offsets=offsets, **arrays)

    def test_resampling_support_protects_training_inputs_and_keeps_alignment(self):
        from brainmu_mcp.analysis.readouts import compare_neural_representations

        entry = registry()["human/eeg"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: pp.full_window_tokens(entry))
        fs = 512
        signal = np.random.default_rng(0).normal(0, 1e-5, (2, 6 * fs))
        clock = 20 + np.arange(signal.shape[1] + 1) / fs * 1.001
        z = dict(data=signal, fs=fs, timestamps_s=clock[:-1], t_end_s=clock[-1])
        plan = plan_windows(tok, z, entry.key, window_s=1., rate_hz=256.)
        native = plan_windows(tok, z, entry.key, window_s=1.)
        np.testing.assert_array_equal(plan.times, native.times)
        self.assertNotIn("window_source_times_s", native.arrays)
        sliced = plan_windows(tok, dict(data=signal.reshape(2, 6, fs).swapaxes(0, 1), fs=fs),
                              entry.key, rate_hz=256.)
        self.assertNotIn("window_source_times_s", sliced.arrays)
        # Change only the first test sample. Filtering reaches into the preceding window.
        train = [plan.prepare(i)[0].input for i in range(3)]
        reference = native.prepare(2)[0].input
        signal[0, 3 * fs] += 1e-4
        np.testing.assert_array_equal(native.prepare(2)[0].input, reference)
        changed = [not np.array_equal(a, plan.prepare(i)[0].input) for i, a in enumerate(train)]
        self.assertEqual(changed, [False, False, True])
        source = plan.arrays["window_source_times_s"]
        np.testing.assert_array_equal(source[2], clock[[768, 1791]])
        self.bundle(plan.times, [[0, 0]] * 6, np.arange(6)[:, None] + [0, 1],
                    extra=dict(plan.extra, clock_source="timestamps_s"), window_times_s=plan.times,
                    window_token_offsets=np.arange(7), window_source_times_s=source)
        np.savez(self.src, window_times_s=plan.times, targets=np.arange(6.), fold=np.repeat([-1, 4], 3))
        select_neural_tokens(self.root, self.out, time_range_s=[20., 25.])
        with np.load(self.out) as saved:
            np.testing.assert_array_equal(saved["window_source_times_s"], source[:5])
        for key, path in [("bundle_dir", self.root), ("selection_npz_path", self.out)]:
            out = self.root / (key + ".npz")
            result = compare_neural_representations(**{key: path}, targets_npz_path=self.src,
                                                    task_type="regression", representations=["ids"],
                                                    output_npz_path=out)
            self.assertEqual(result["cv"]["folds"][0]["shared_context_purged"], 1)
            with np.load(out) as saved:
                np.testing.assert_array_equal(saved["train_rows_0"], np.flatnonzero(~np.array(changed)))
                np.testing.assert_array_equal(saved["window_times_s"], plan.times[:len(saved["fold"])])

    def test_interpolation_and_count_conservation_share_only_boundary_samples(self):
        for name, fs, rate, width, expected in (("human/eeg", 64, 128, 1., [[0, 65], [64, 129]]),
                                                ("mouse/spike", 50, 20, .25, [[0, 13], [12, 25]])):
            with self.subTest(entry=name):
                entry = registry()[name]
                tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: pp.full_window_tokens(entry))
                signal = np.ones((2, 4 * fs))
                plan = plan_windows(tok, dict(data=signal, fs=fs), name, window_s=width, rate_hz=rate)
                source = plan.arrays["window_source_times_s"]
                np.testing.assert_allclose(source[:2] * fs, expected)
                original = [plan.prepare(i)[0].input for i in range(3)]
                signal[0, expected[1][0]] += 1
                changed = [not np.array_equal(a, plan.prepare(i)[0].input) for i, a in enumerate(original)]
                self.assertEqual(changed, [True, True, False])

    def test_one_selection_shares_rows_across_stages(self):
        names = ["encoder_features", "prequant", "codevec", "decoder_features"]
        self.bundle([[0, 1], [1, 2], [2, 3], [3, 4]], [[0, 0], [0, 1]] * 2, [[0, 2], [2, 4]],
                    extra={"representations_saved": names}, window_trial_id=["a", "b"])
        for i, name in enumerate(names):
            np.save(self.root / f"{name}_flat.npy", np.arange(4)[:, None] + 10 * i)
        select_neural_tokens(self.root, self.out, trial_ids=["b"], representation=["ids", *names])
        with np.load(self.out) as data:
            np.testing.assert_array_equal(data["token_indices"], [2, 3])
            np.testing.assert_array_equal(data["trial_token_indices"], [0, 1])
            for i, name in enumerate(names):
                np.testing.assert_array_equal(data[name], data["ids"] + 10 * i)
        for bad in ([], ["ids", "missing"]):
            with self.assertRaisesRegex(ValueError, "representation"):
                select_neural_tokens(self.root, self.src, representation=bad)
        (self.root / "decoder_features_flat.npy").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "decoder_features"):
            select_neural_tokens(self.root, self.src, representation=names)
        self.assertFalse(self.src.exists())

    def test_side_info_keeps_full_windows_once_for_overlapping_trials(self):
        times = np.array([[i, i + 1] for i in range(6)])
        side = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.bundle(times, [[0, 0], [0, 1]] * 3, [[0, 2], [2, 4], [4, 6]],
                    extra=dict(row_labels=["C3", "C4"], n_rows=2),
                    window_times_s=[[0, 2], [2, 4], [4, 6]], window_side_summary=side)
        np.savez(self.src, trial_id=["a", "b"], onset_s=[2.75, 3.1], duration_s=[1.5, .4])
        report = select_neural_tokens(self.root, self.out, trials_npz_path=self.src, representation=["ids", "side_info"])
        self.assertEqual(report["side_info"]["n_windows"], 2)
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["trial_token_indices"], [0, 1, 2, 1])
            np.testing.assert_array_equal(z["window_indices"], [1, 1, 2])
            np.testing.assert_array_equal(z["source_window_indices"], [1, 2])
            np.testing.assert_array_equal(z["window_times_s"], [[2, 4], [4, 6]])
            np.testing.assert_array_equal(z["window_mean"], side[1:, None, :2])
            np.testing.assert_array_equal(z["window_log_scale"], side[1:, None, 2:])
            np.testing.assert_array_equal(z["row_labels"], ["C3", "C4"])
            self.assertNotIn("window_row_valid", z)
            self.assertNotIn("side_units", z)
        empty = self.root / "empty.npz"
        select_neural_tokens(self.root, empty, time_range_s=[6, 7], representation="side_info")
        with np.load(empty) as z:
            self.assertEqual(z["window_mean"].shape, (0, 1, 2))
            self.assertEqual(z["window_times_s"].shape, (0, 2))

    def test_side_info_filters_slots_and_rows_across_blocks(self):
        units = [["dff"] * 3, ["au"] * 3]
        side = np.arange(12, dtype=np.float32).reshape(1, 12)
        self.bundle([[0, 1]] * 2, [[0, 0]] * 2, [[0, 1, 2]],
                    extra=dict(entry="mouse/calcium", n_rows=3, row_labels=["A", "B", "C"]),
                    window_times_s=[[0, 1]], window_side_summary=side, side_units=units,
                    window_row_valid=np.ones((1, 2, 3), bool),
                    channel_rows=[0, 0, 1, 1, 2, 2], channel_slots=[0, 1] * 3,
                    channel_names=["a", "a2", "b", "b2", "c", "c2"],
                    channel_regions=["left"] * 4 + ["right"] * 2,
                    token_sensor_bits=np.array([[240], [160]], dtype=np.uint8))
        select_neural_tokens(self.root, self.out, channels=["a", "c2"], regions=["right"], representation="side_info")
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["token_indices"], [1])
            np.testing.assert_array_equal(z["side_units"], units)
            mask = np.zeros((1, 2, 3), bool)
            mask[0, 1, 2] = True
            np.testing.assert_array_equal(z["window_row_valid"], mask)
            np.testing.assert_array_equal(z["window_mean"], np.where(mask, 5., np.nan))
            np.testing.assert_array_equal(z["window_log_scale"], np.where(mask, 11., np.nan))

    def test_reject_unavailable_or_malformed_side_info(self):
        valid = dict(window_side_summary=np.ones((1, 2)))
        for extra, arrays, reason in [
            (dict(entry="human/fmri_dynamic"), valid, "fMRI"),
            (dict(bundle_type="brainrosetta_tokens_v1"), valid, "BrainRosetta"),
            ({}, {}, "window_side_summary"),
            ({}, dict(window_side_summary=[[0., np.inf]]), "window_side_summary"),
            ({}, dict(window_side_summary=[[0., 1., 2.]]), "window_side_summary"),
            ({}, dict(**valid, window_row_valid=[[True]]), "window_row_valid"),
            ({}, dict(**valid, side_units=["V"]), "side_units"),
        ]:
            with self.subTest(reason=reason):
                self.bundle([[0, 1]], [[0, 0]], [[0, 1]], extra=dict(row_labels=["C3"], n_rows=1, **extra),
                            window_times_s=[[0, 1]], **arrays)
                with self.assertRaisesRegex(ValueError, reason):
                    select_neural_tokens(self.root, self.out, representation="side_info")
                self.assertFalse(self.out.exists())

    def test_affine_clock_and_gaps(self):
        clock = fit_clock([[1e9, 0], [1e9 + 10, 10.01], [1e9 + 20, 20.02]])
        np.testing.assert_allclose(clock.map([1e9 + 1, 1e9 + 2]), [1.001, 2.002])
        self.assertEqual(clock.summary(np.array([0, 1e9]))["extrapolated_points"], 1)
        with self.assertRaisesRegex(ValueError, "residual"):
            fit_clock([[0, 0], [10, 11], [20, 20]])
        for bad in ([], [[0, 0], [1, 0]], [[1, np.nan]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                fit_clock(bad)
        self.bundle([], [], [[0, 0]], window_times_s=[[5, 6], [6, 7], [7, 8]])
        np.savez(self.src, values=[2., 3., 4.], timestamps_s=[0., 1., 3.])
        r = align_to_neural_windows(self.root, self.src, self.out, sync_points_s=[[0, 5]])
        self.assertEqual(r["empty_windows"], 1)
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["sample_ranges"], [[0, 1], [1, 2], [2, 2]])
            np.testing.assert_array_equal(z["targets"][:, 0], [2., 3., np.nan])
        with self.assertRaises(FileExistsError):
            align_to_neural_windows(self.root, self.src, self.out)
        np.savez(self.src, values=[1, 2], timestamps_s=[1., 0.])
        with self.assertRaisesRegex(ValueError, "increase"):
            align_to_neural_windows(self.root, self.src, self.out)

    def test_shared_trial_table_and_simultaneous_events(self):
        trials = self.root / "trials.npz"
        np.savez(trials, trial_id=[7, 2, 5], stimulus_id=["A", "A", "B"], onset_s=[1., 0., 4.],
                 duration_s=[1., 2., .5], labels=["L", "R", "L"], fold=[0, 1, 2])
        np.savez(self.src, timestamps_s=[10., 10.5, 10.5, 11.], event_id=[1, 2, 3, 4],
                 values=["cue", "left", "right", "outside"])
        r = align_to_neural_windows(samples_npz_path=self.src, output_npz_path=self.out, trials_npz_path=trials,
                                    sync_points_s=[[10, 0], [11, 2]])
        self.assertEqual((r["shared_events"], r["unmatched_events"], r["empty_windows"]), (2, 1, 1))
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["sample_ranges"], [[1, 3], [0, 3], [4, 4]])
            np.testing.assert_array_equal(z["event_times_s"], [0, 1, 1, 2])
            np.testing.assert_array_equal(z["event_values"][1:3], ["left", "right"])
            np.testing.assert_array_equal(z["trial_id"], [7, 2, 5])
            np.testing.assert_array_equal(z["labels"], ["L", "R", "L"])
            self.assertNotIn("targets", z)
        self.bundle([[0, 1], [1, 2]], [[0, 0], [0, 1]], [[0, 2]])
        query = self.root / "query.npz"
        select_neural_tokens(self.root, query, trials_npz_path=trials, trial_ids=["7", "5"])
        with np.load(query) as z:
            np.testing.assert_array_equal(z["trial_id"], [7, 5])
            np.testing.assert_array_equal(z["stimulus_id"], ["A", "B"])
            np.testing.assert_array_equal(z["fold"], [0, 2])
            np.testing.assert_array_equal(z["trial_offsets"], [0, 1, 1])

    def test_trial_ranges_means_and_missing_responses(self):
        trials = self.root / "trials.npz"
        np.savez(trials, trial_id=["a", "b"], onset_s=[0., 2.])
        for mode, args in [("events", dict(timestamps_s=[], event_id=np.array([], dtype=int))),
                           ("ranges", dict(timestamps_s=[.1, .3, 1.])),
                           ("mean", dict(timestamps_s=[.1, .3, 1.], values=[1., 3., 5.]))]:
            np.savez(self.src, **args)
            out = self.root / (mode + ".npz")
            r = align_to_neural_windows(None, self.src, out, trials_npz_path=trials, trial_window_s=[0, 1])
            self.assertEqual(r["mode"], mode)
            with np.load(out) as z:
                np.testing.assert_array_equal(z["sample_counts"], [0 if mode == "events" else 2, 0])
                if mode == "mean":
                    np.testing.assert_array_equal(z["targets"][:, 0], [2., np.nan])
                else:
                    self.assertNotIn("targets", z)

    def test_reject_ambiguous_or_corrupt_inputs(self):
        trials = self.root / "trials.npz"
        np.savez(trials, trial_id=[1], onset_s=[0.], duration_s=[1.])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            align_to_neural_windows(self.root, self.src, self.out, trials_npz_path=trials)
        for args in [dict(timestamps_s=[1., 1.]), dict(timestamps_s=[np.nan]),
                     dict(timestamps_s=[1., 0.], event_id=[1, 2]), dict(timestamps_s=[0., 1.], event_id=[1, 1]),
                     dict(timestamps_s=[0.], event_id=[1], values=[1, 2]), dict(timestamps_s=[0.], values=["a"])]:
            np.savez(self.src, **args)
            with self.assertRaises(ValueError):
                align_to_neural_windows(None, self.src, self.out, trials_npz_path=trials)
        np.savez(trials, trial_id=["a", "a"], onset_s=[0., 1.])
        with self.assertRaisesRegex(ValueError, "unique"):
            align_to_neural_windows(None, self.src, self.out, trials_npz_path=trials, trial_window_s=[0, 1])
        self.assertFalse(self.out.exists())

    def test_crop_visual_clock_before_frame_budget(self):
        np.savez(self.src, images=np.zeros((10, 2, 2, 3)), timestamps_s=np.arange(10.))
        clock = fit_clock([[0., 10.], [10., 30.]])
        _, ts = _extract_frames(self.src, t_range_s=tuple(clock.inverse([16., 22.])), max_frames=2)
        np.testing.assert_array_equal(clock.map(ts), [16., 20.])
        with self.assertRaisesRegex(ValueError, "No frames"):
            _extract_frames(self.src, t_range_s=(10., 12.))

    def test_shared_token_and_roundoff_at_trial_end(self):
        t = 0.696 + 3.
        self.bundle([[.696, t], [t, t + 3]], [[0, 0], [0, 0]], [[0, 1], [1, 2]])
        np.savez(self.src, trial_id=["A", "B", "C"], onset_s=[0., 2., 9.], duration_s=[3., 2., 1.])
        report = select_neural_tokens(self.root, self.out, trials_npz_path=self.src,
                                      sync_points_s=[[0, .696]], time_range_s=[0.696, 3.696])
        self.assertEqual((report["empty_trials"], report["n_tokens"]), (1, 1))
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["trial_offsets"], [0, 1, 2, 2])
            np.testing.assert_array_equal(z["trial_token_indices"], [0, 0])
            self.assertEqual(json.loads(z["selection_json"].item())["filters"]["time_range_s"], [.696, 3.696])
        select_neural_tokens(self.root, self.root / "second.npz", time_range_s=[3.696, 6.696])
        with np.load(self.root / "second.npz") as z:
            np.testing.assert_array_equal(z["token_indices"], [1])

    def test_repeated_trial_clock_different_blocks(self):
        times = [[-1, 0], [0, 1]] * 4
        self.bundle(times, [[0, 0], [0, 1]] * 4, [[0, 2, 4], [4, 6, 8]],
                    window_trial_id=["b", "a"], channel_rows=[0, 1, 2, 3], channel_slots=[0] * 4,
                    channel_names=["A", "B", "C", "D"], channel_regions=["one", "one", "two", "two"],
                    token_sensor_bits=np.array([[192], [192], [64], [192]] * 2, dtype=np.uint8))
        np.savez(self.src, trial_id=["a", "b"], onset_s=[0., 0.])
        select_neural_tokens(self.root, self.out, channels=["C"], regions=["two"],
                             trials_npz_path=self.src, trial_window_s=[-1, 1], time_mode="center")
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["token_indices"], [3, 7])
            np.testing.assert_array_equal(z["trial_token_indices"], [1, 0])
        select_neural_tokens(self.root, self.root / "b.npz", trial_ids=["b"], regions=["two"])
        with np.load(self.root / "b.npz") as z:
            np.testing.assert_array_equal(z["token_indices"], [2, 3])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            select_neural_tokens(self.root, self.out, channels=["E"])

    def test_external_trials_require_explicit_time_match_to_cross_source_ids(self):
        self.bundle([[0, 1], [1, 2], [2, 3], [3, 4]], [[0, 0], [0, 1]] * 2, [[0, 2], [2, 4]],
                    extra={"clock_source": "window_times_s"}, window_trial_id=["a", "b"])
        np.savez(self.src, trial_id=["independent"], onset_s=[1.5], duration_s=[1.])
        same_id = select_neural_tokens(self.root, self.out, trials_npz_path=self.src)
        self.assertEqual((same_id["trial_match"], same_id["unmatched_trial_ids"], same_id["n_tokens"]), ("id", 1, 0))
        self.assertIn("trial_match='time'", same_id["trial_scope"])
        by_clock = self.root / "clock.npz"
        report = select_neural_tokens(self.root, by_clock, trials_npz_path=self.src, trial_match="time")
        self.assertEqual((report["trial_match"], report["n_tokens"]), ("time", 2))
        with np.load(by_clock) as z:
            np.testing.assert_array_equal(z["token_indices"], [1, 2])
            np.testing.assert_array_equal(z["trial_id"], ["independent"])
        with self.assertRaisesRegex(ValueError, "trials_npz_path"):
            select_neural_tokens(self.root, self.out, trial_match="id")
        self.bundle([[0, 1]], [[0, 0]], [[0, 1]], extra={"clock_source": "trial_order"}, window_trial_id=["a"])
        with self.assertRaisesRegex(ValueError, "physical time"):
            select_neural_tokens(self.root, self.out, trials_npz_path=self.src, trial_match="time")

    def test_meg_slot_observation_and_source_geometry(self):
        entry = registry()["human/meg"]
        groups = [pp.GroupSignal("mag", np.ones((1, 8)), 400, unit="T", channel_names=["MEG 0111"]),
                  pp.GroupSignal("grad_planar", np.ones((1, 8)), 400, unit="T/m", channel_names=["MEG 0113"])]
        z = dict(groups=["mag", "grad_planar"], space="device", xyz_unit="m",
                 channel_xyz_mag=[[1, 2, 3]], channel_xyz_grad_planar=[[1, 2, 3]])
        extra, fields = sensor_geometry(z, *pp._mapping(entry, groups))
        self.assertEqual(extra["space"], "device")
        np.testing.assert_array_equal(fields["channel_slots"], [0, 2])
        np.testing.assert_array_equal(fields["channel_rows"], [0, 0])
        mask = np.zeros((3, 8, 16), bool)
        mask[2, 0, 8] = True
        mask[0, 0, 1] = True
        bits = observed_sensors(mask, np.array([[0, 0], [0, 1]]), entry.patch)
        np.testing.assert_array_equal(bits, [[128, 0, 0], [0, 0, 128]])
        with self.assertRaisesRegex(ValueError, "xyz_unit"):
            sensor_geometry(dict(z, xyz_unit=""), *pp._mapping(entry, groups))

    def test_calcium_keeps_final_frame_and_excludes_next_behavior_sample(self):
        # Allen example clock. At this rate (59 / fs) * fs is one ULP past sample 59.
        fs = 10.049241282283683
        times = np.linspace(66.42507, 72.29535, 60)
        end = 72.39484  # next native frame, 20 microseconds before times[-1] + 1/fs
        entry = registry()["mouse/calcium"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: pp.full_window_tokens(entry))
        dff = np.sin(np.arange(60))[None, :]
        dff[0, 23] = np.nan
        source = dict(groups=["dff", "event"], data_dff=dff, data_event=np.ones_like(dff),
                      timestamps_s=times, fs=fs, t_end_s=end)
        plan = plan_windows(tok, source, entry.key)
        [obs] = plan.prepare(0)
        np.testing.assert_array_equal(obs.mask[0, :1], np.isfinite(dff))
        self.assertTrue(obs.mask[1, 0].all())
        # A window beginning one sample later loses only the trailing padding.
        [late] = pp.prepare_grid(entry, pp.GroupSignal("dff", dff, fs), window_start_s=1 / fs, n_time=60)
        np.testing.assert_array_equal(late.mask[0, 0], np.r_[np.isfinite(dff[0, 1:]), False])
        np.testing.assert_array_equal(plan.times, [[times[0], end]])
        np.testing.assert_allclose(plan.token_times(0, np.array([59]), 1, 1 / fs),
                                   [[times[-1], end]], rtol=0, atol=1e-12)
        self.bundle([], [], [[0, 0]], window_times_s=plan.times)
        np.savez(self.src, timestamps_s=[times[-1], 72.32851, 72.36168, end])
        align_to_neural_windows(self.root, self.src, self.out)
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["sample_ranges"], [[0, 3]])

    def test_fractional_rate_contiguous_windows_keep_all_samples(self):
        fs = 10.049241282283683
        entry = registry()["mouse/calcium"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: pp.full_window_tokens(entry))
        for n in (60, 61):
            ts = 66.42507 + np.arange(n + 1) / fs
            source = dict(groups=["dff"], data_dff=np.sin(np.arange(n))[None], fs=fs,
                          timestamps_s=ts[:-1], t_end_s=ts[-1])
            for stride in (None, 1.):
                plan = plan_windows(tok, source, entry.key, window_s=1., stride_s=stride)
                np.testing.assert_array_equal(plan.times[:, 0], ts[:-1:10])
                np.testing.assert_array_equal(plan.times[:, 1], np.r_[ts[10:n:10], ts[-1]])
                observations = sum(plan.prepare(i)[0].mask.sum() for i in range(len(plan.times)))
                self.assertEqual(observations, n)

    def test_short_behavior_tail_is_observed(self):
        entry = registry()["behavior/continuous"]
        data = dict(data=np.arange(61.), fs=30., variable="running_speed", unit="cm/s")
        plan = plan_windows(SimpleNamespace(entry=lambda _: entry), data, entry.key, window_s=1.)
        np.testing.assert_allclose(plan.times, [[0, 1], [1, 2], [2, 61/30]])
        self.assertEqual(plan.prepare(2)[0].mask.sum(), 1)

    def test_behavior_partial_token_uses_measured_end(self):
        entry = registry()["behavior/continuous"]
        times = 7 + np.arange(20) / 30
        end = times[-1] + .032
        source = dict(data=np.arange(20.), variable="running_speed", unit="cm/s")
        plan = plan_windows(SimpleNamespace(entry=lambda _: entry),
                            dict(source, timestamps_s=times, t_end_s=end), entry.key)
        np.testing.assert_array_equal(plan.token_times(0, np.array([1, 2]), 8, 8 / 30),
                                      [[times[8], times[16]], [times[16], end]])
        np.savez(self.src, **source, timestamps_s=times, t_end_s=end)
        self.assertFalse(validate_prepared_npz(self.src, entry.key)["errors"])
        for value in [times[-1], times[0], np.nan, np.inf, [], [end, end], "invalid"]:
            with self.subTest(t_end_s=value):
                np.savez(self.src, **source, timestamps_s=times, t_end_s=value)
                self.assertIn("t_end_s", str(validate_prepared_npz(self.src, entry.key)["errors"]))
        np.savez(self.src, **source, fs=30., t_end_s=end)
        self.assertIn("t_end_s", str(validate_prepared_npz(self.src, entry.key)["errors"]))

    def test_real_clock_and_presliced_validation(self):
        entry = registry()["human/eeg"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: pp.full_window_tokens(entry))
        times = 42. + np.arange(256) / 255.98
        signal = np.random.default_rng(0).normal(0, 1e-5, (2, 256))
        z = dict(data=signal, fs=256., timestamps_s=times)
        plan = plan_windows(tok, z, entry.key, .5, .25)
        np.testing.assert_array_equal(plan.times[1], [times[64], times[192]])
        np.testing.assert_array_equal(plan.token_times(1, np.array([1, 15]), 8, 8 / 256),
                                      [[times[72], times[80]], [times[184], times[192]]])
        # A genuine half-sample delay must still interpolate, even at the native rate.
        shifted = plan_windows(tok, z, entry.key, .5, 64.5 / 256)
        [obs] = shifted.prepare(1)
        np.testing.assert_allclose(obs.to_physical(obs.input)[0, :2, :128],
                                   (signal[:, 64:192] + signal[:, 65:193]) / 2, atol=1e-11)
        times[129:] += 2.
        np.savez(self.src, **z)
        self.assertIn("Gap", str(validate_prepared_npz(self.src, entry.key)["errors"]))
        np.savez(self.src, data=signal[None], fs=256., window_times_s=[[0., 10.]])
        self.assertIn("duration", str(validate_prepared_npz(self.src, entry.key)["errors"]))

    def test_voxel_crop_support_and_affine(self):
        affine = np.diag([2., 2., 2., 1.])
        geometry = dict(space="MNI", affine=affine.tolist())
        shifted = affine.copy()
        shifted[0, 3] = 1
        with self.assertRaisesRegex(ValueError, "template_affine"):
            volume_geometry(dict(geometry, template_affine=shifted), registry()["human/fmri_dynamic"])
        brain = np.ones((5, 2, 2), bool)
        brain[1, 0, 0] = False
        placement = dict(source=[[1, 5], [0, 2], [0, 2]], destination=[[0, 4], [0, 2], [0, 2]])
        extra = dict(entry="human/fmri_dynamic", volume_placement=placement, grid_shape=[1, 2, 1, 1],
                     patch_shape=[2, 2, 2, 2], **geometry)
        self.bundle([[0, 3]] * 2, [[0, 0, 0, 0], [0, 1, 0, 0]], [[0, 2]], extra=extra, brain_mask=brain)
        mask = np.zeros_like(brain)
        mask[:, 0, 0] = True
        np.savez(self.src, roi_mask=mask, **geometry)
        support = self.root / "support.npz"
        mask[3:] = False
        np.savez(support, roi_mask=mask, **geometry)
        report = select_neural_tokens(self.root, self.out, roi_npz_path=self.src, support_npz_path=support)
        self.assertEqual(report["roi"]["observed_roi_voxels"], 1)
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["voxel_bounds"], [[[1, 3], [0, 2], [0, 2]]])
            np.testing.assert_array_equal(z["valid_voxel_count"], [7])
        np.savez(support, roi_mask=mask, space="MNI", affine=shifted)
        with self.assertRaisesRegex(ValueError, "affine"):
            select_neural_tokens(self.root, self.out, roi_npz_path=self.src, support_npz_path=support)
