"""Whole-run fMRI statistics, frame selection, and bounded input diagnostics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from brainmu_tokenizer_v2 import preprocess as pp
from brainmu_tokenizer_v2._vendor.data.registry import registry

from brainmu_mcp.array_io import open_npz
from brainmu_mcp.braintoken.joint import joint_metadata
from brainmu_mcp.braintoken.validator import (
    _scale_sample,
    _unit_scale_checks,
    validate_prepared_npz,
)
from brainmu_mcp.braintoken.volume import _volume_statistics, prepare_volume_run
from brainmu_mcp.braintoken.windows import _volume_plan
from brainmu_mcp.representations.spatial import volume_overlap


class VolumeTests(unittest.TestCase):
    @staticmethod
    def excerpt():
        data = np.zeros((3, 97, 115, 97), np.float32)
        data[:, 35, 55, 45] = [14, 18, 22]
        mask = data[0] > 0
        return dict(frames=data, brain_mask=mask, frame_indices=[100, 101, 105], n_frames=522,
                    mean_volume=mask * 10., std_volume=mask * 2., std_floor=.1, global_mean=10.,
                    global_std=2., tr_s=.8, t_start_s=.351, affine=np.diag([2., 2., 2., 1.]))

    def test_excerpt_uses_recorded_indices_and_whole_run_maps(self):
        z = self.excerpt()
        entry = registry()["human/fmri_dynamic"]
        volume = prepare_volume_run(z, entry)
        plan = _volume_plan(entry, volume)
        np.testing.assert_array_equal(plan.arrays["frame_pairs"], [[100, 102], [105, 106]])
        np.testing.assert_allclose(plan.times, [[80.351, 81.951], [84.351, 85.151]])
        self.assertEqual(plan.extra["run_shape"], [522, 97, 115, 97])
        self.assertNotIn("space", plan.extra)
        with self.assertRaisesRegex(ValueError, "space"):
            volume_overlap(plan.arrays, plan.extra, None, None)
        for i, expected in enumerate(([2., 4.], [6.])):
            block, = plan.prepare(i)
            np.testing.assert_array_equal(block.input[block.mask], expected)
        static = registry()["human/fmri_static"]
        other = _volume_plan(static, prepare_volume_run(z, static))
        np.testing.assert_allclose(other.times, [[.351, 417.951]])
        self.assertEqual(plan.extra["run_sha256"], other.extra["run_sha256"])
        volume.frame_indices[-1] += 1
        self.assertNotEqual(plan.extra["run_sha256"], joint_metadata(volume)["run_sha256"])

    def test_sidecar_clock_is_applied_once_and_is_traceable(self):
        z = self.excerpt()
        z["StartTime"] = z.pop("t_start_s")
        z["RepetitionTime"] = .8
        entry = registry()["human/fmri_dynamic"]
        plan = _volume_plan(entry, prepare_volume_run(z, entry))
        self.assertEqual(plan.extra["time_origin_source"], "StartTime")
        np.testing.assert_allclose(plan.times[0], [80.351, 81.951], atol=1e-10, rtol=0)
        same = prepare_volume_run(dict(z, t_start_s=.351), entry)
        np.testing.assert_array_equal(_volume_plan(entry, same).times, plan.times)
        for conflict in (dict(t_start_s=0.), dict(RepetitionTime=.9), dict(StartTime="bad")):
            with self.assertRaisesRegex(ValueError, "Time|t_start_s"):
                prepare_volume_run({**z, **conflict}, entry)
        del z["StartTime"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.npz"
            for origin in ({}, dict(t_start_s=0.)):
                np.savez_compressed(path, **z, **origin)
                report = validate_prepared_npz(path, entry.key)
                self.assertFalse(report["errors"])
                self.assertEqual("StartTime" in str(report["warnings"]), not origin)

    def test_reject_incomplete_or_ambiguous_excerpt(self):
        z = self.excerpt()
        entry = registry()["human/fmri_dynamic"]
        for ids in ([0, 1], [0., 1., 2.], [1, 1, 2], [-1, 0, 1], [0, 1, 522], np.array([3, 1, 2], "u8")):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "frame_indices"):
                prepare_volume_run(dict(z, frame_indices=ids), entry)
        for key, value in (("global_std", 42.), ("std_floor", 0.), ("global_mean", np.inf),
                           ("mean_volume", [1.]), ("std_volume", -z["std_volume"]),
                           ("frame_pairs", [[0, 2]]), ("run", z["frames"])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                prepare_volume_run({**z, key: value}, entry)
        del z["std_volume"]
        with self.assertRaisesRegex(ValueError, "std_volume"):
            prepare_volume_run(z, entry)

    def test_warn_only_when_source_pairing_changes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.npz"
            for ids in ([100, 101, 522], [101, 102, 522], [100, 101, 521]):
                z = dict(self.excerpt(), frame_indices=ids, n_frames=523, space="MNI")
                np.savez_compressed(path, **z)
                report = validate_prepared_npz(path, "human/fmri_dynamic")
                self.assertFalse(report["errors"])
                self.assertEqual("default pairing" in str(report["warnings"]), ids != [100, 101, 522])

    def test_chunked_statistics_and_canvas_are_exact(self):
        entries = registry()
        rng = np.random.default_rng(13)
        values = rng.normal(105, 7, size=(129, 17, 23, 29))
        template = rng.random(values.shape[1:]) > 0.2
        values[:, 0] = 0
        for order, dtype in (("C", np.float32), ("F", np.float64)):
            with self.subTest(order=order):
                run = np.array(values, order=order, dtype=dtype)
                run.flags.writeable = False
                reference = pp.volume_statistics(run, template)
                result = _volume_statistics(run, template)
                for name, expected in vars(reference).items():
                    np.testing.assert_array_equal(getattr(result, name), expected)
                for key, frames in (("human/fmri_dynamic", run[-2:]), ("human/fmri_static", None)):
                    before = pp.prepare_volume(entries[key], reference, frames=frames, tr_s=1.5)
                    after = pp.prepare_volume(entries[key], result, frames=frames, tr_s=1.5)
                    np.testing.assert_array_equal(after.input, before.input)
                    np.testing.assert_array_equal(after.mask, before.mask)

    def test_odd_tail_and_explicit_pairs_share_whole_run_stats(self):
        grid = (97, 115, 97)
        run = np.zeros((3, *grid), np.float32)
        run[:, 10:20, 20:30, 30:40] = np.array([10, 20, 60])[:, None, None, None]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bold.npz"
            np.savez_compressed(p, run=run, tr_s=1.5, template_mask=run[0] > 0, t_start_s=0.696)
            volumes = []
            with open_npz(p) as z:
                report = validate_prepared_npz(p, "human/fmri_dynamic", _source=z, _volumes=volumes)
                self.assertEqual(report["status"], "pass")
                volume, = volumes
                self.assertTrue(np.shares_memory(volume.run, z["run"]))
                np.testing.assert_array_equal(volume.pairs, [[0, 2], [2, 3]])
                self.assertEqual(volume.t_start_s, 0.696)
                dynamic = _volume_plan(registry()["human/fmri_dynamic"], volume)
                np.testing.assert_allclose(dynamic.times, [[0.696, 3.696], [3.696, 5.196]])
                self.assertEqual(dynamic.prepare(1)[0].n_time, 1)
                static_entry = registry()["human/fmri_static"]
                static = _volume_plan(static_entry, prepare_volume_run(z, static_entry))
                np.testing.assert_allclose(static.times, [[0.696, 5.196]])
                np.testing.assert_allclose(static.token_times(0, np.array([0]), 1, 4.5), static.times)
                selected = prepare_volume_run(dict(z, frame_pairs=[[1, 3]]), registry()["human/fmri_dynamic"])
                self.assertEqual(selected.stats.global_mean, 30.0)
                np.testing.assert_array_equal(selected.pairs, [[1, 3]])

    def test_reject_invalid_inputs_before_inference(self):
        grid = (97, 115, 97)
        z = {"run": np.zeros((3, *grid), np.float32), "template_mask": np.ones(grid, bool), "tr_s": 1.5}
        entry = registry()["human/fmri_dynamic"]
        for pairs in ([], [1, 2], [[0, 1.5]], [[-1, 1]], [[1, 1]], [[0, 3]], [[2, 4]]):
            with self.subTest(pairs=pairs), self.assertRaisesRegex(ValueError, "frame_pairs"):
                prepare_volume_run(dict(z, frame_pairs=pairs), entry)
        with self.assertRaisesRegex(ValueError, "dynamic"):
            prepare_volume_run(dict(z, frame_pairs=[[0, 2]]), registry()["human/fmri_static"])
        for key, value in (("tr_s", np.nan), ("tr_s", [1, 2]), ("tr_s", 0), ("t_start_s", np.inf),
                           ("template_mask", np.zeros(grid)), ("template_mask", np.full(grid, 0.5)),
                           ("run", z["run"].transpose(1, 2, 3, 0))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                prepare_volume_run({**z, key: value}, entry)


class ScaleTests(unittest.TestCase):
    @patch("brainmu_mcp.braintoken.validator._SAMPLE_LIMIT", 4)
    def test_exact_fraction_and_spo2_threshold_with_sampled_p99(self):
        for center in ([1, 2], [1, 2.5], [1.5], [2]):
            values = np.array([0.8, 0.9, np.nan, *center, np.inf, 96, 98])
            finite = values[np.isfinite(values)]
            sample, count, stride, low = _scale_sample(values, True)
            self.assertEqual(low, np.median(finite) <= 1.5)
            self.assertEqual(count, len(finite))
            np.testing.assert_array_equal(sample, finite[::stride])
        errors = []
        values = np.array([[10, 20, np.nan, -30, 40, -60]])
        report = _unit_scale_checks("human/eeg", "eeg", "V", values, errors, [])
        self.assertEqual(report["finite_fraction"], round(5 / 6, 5))
        self.assertEqual(report["abs_p99_finite_sample_stride"], 2)
        self.assertIn("microvolts", errors[0])
