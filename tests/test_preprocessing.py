"""CPU regression tests for EEG quality control and tokenizer inputs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from brainmu_mcp.analysis.decoding_suite import _classical_bandpower_features
from brainmu_mcp.analysis.neuro_standard import run_standard_neuro_analysis
from brainmu_mcp.analysis.preprocessing import assess_and_preprocess_signal


class SpectralSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "clean.npz"
        self.signal = {
            "fs": 100, "channel_names": ["C3"],
            "data": np.random.default_rng(4).normal(0, 1e-6, size=(1, 600)),
            "stage_json": json.dumps([{"label": name, "start_s": t, "end_s": t + 2}
                                       for t, name in [(0, "baseline"), (2, "task"), (4, "recovery")]]),
        }

    def test_stage_with_too_few_samples_has_no_estimate(self):
        mask = np.ones(600, dtype=bool)
        mask[210:450] = False
        np.savez(self.path, **self.signal, sample_clean_mask=mask)
        report = run_standard_neuro_analysis(self.path, self.root)
        usage = report["sample_selection"]
        self.assertEqual(usage["baseline_used_samples"], 200)
        self.assertEqual(usage["minimum_stage_samples"], 20)
        self.assertEqual(usage["baseline_spectrogram_frames"], 6)
        task = report["stage_band_modulation"]["task"]
        self.assertEqual(task["status"], "insufficient_samples")
        self.assertEqual((task["n_samples"], task["n_clean_samples"], task["n_used_samples"]), (200, 10, 0))
        self.assertEqual(task["bands_db_vs_baseline"], {})
        recovery = report["stage_band_modulation"]["recovery"]
        self.assertEqual(recovery["n_used_samples"], 150)
        self.assertTrue(recovery["bands_db_vs_baseline"])

    def test_repeated_stages_retain_blocks_and_pool_samples(self):
        fs = 100
        t = np.arange(1600) / fs
        stages = [{"label": name, "start_s": i * 4, "end_s": (i + 1) * 4}
                  for i, name in enumerate(["rest", "task", "rest", "task"])]
        data = np.sin(2 * np.pi * 10 * t) * np.where(t < 8, 1e-5, 2e-5)
        np.savez(self.path, data=data[None], fs=fs, channel_names=["C3"], stage_json=json.dumps(stages))
        with patch("brainmu_mcp.analysis.neuro_standard._render_standard_neuro_figure"):
            report = run_standard_neuro_analysis(self.path, self.root, baseline_window_s=(8., 12.))
        self.assertEqual(report["baseline_source"], "explicit")
        for name, first in (("rest", 0), ("task", 4)):
            pooled = report["stage_band_modulation"][name]
            self.assertEqual(pooled["n_used_samples"], 800)
            early, late = pooled["blocks"]
            self.assertEqual(early["interval_s"], [first, first + 4])
            self.assertEqual(late["interval_s"], [first + 8, first + 12])
            self.assertAlmostEqual(early["bands_db_vs_baseline"]["Alpha/Mu"], -6.02, delta=0.2)
            self.assertAlmostEqual(late["bands_db_vs_baseline"]["Alpha/Mu"], 0, delta=0.2)

    def test_masked_artifacts_cannot_change_neighboring_band_power(self):
        mask = np.ones(600, dtype=bool)
        mask[200:400] = False
        results = []
        with patch("brainmu_mcp.analysis.neuro_standard._render_standard_neuro_figure"):
            for artifact in (0., 0.1):
                self.signal["data"][:, ~mask] = artifact
                np.savez(self.path, **self.signal, sample_clean_mask=mask)
                results.append(run_standard_neuro_analysis(self.path, self.root)["stage_band_modulation"])
        self.assertEqual(*results)
        self.assertEqual(results[0]["task"]["n_used_samples"], 0)
        with self.assertRaisesRegex(ValueError, "Bandpower window 1.*rejected"):
            _classical_bandpower_features(self.path, np.array([[0., 2.], [2., 4.]]))
        self.assertTrue(np.isfinite(_classical_bandpower_features(self.path, np.array([[4., 6.]]))).all())

    def test_peripheral_rms_preserves_unit_and_requires_a_clock(self):
        np.savez(self.path, **self.signal)
        path = self.root / "peripheral.npz"
        x = np.tile([-1., 1.], 300)
        np.savez(path, data=x)
        with self.assertRaisesRegex(ValueError, "timestamps_s or fs"):
            run_standard_neuro_analysis(self.path, self.root, peripheral_npz_path=path)
        with patch("brainmu_mcp.analysis.neuro_standard._render_standard_neuro_figure"):
            for meta in ({"unit": "cm/s"}, {}):
                np.savez(path, data=x, fs=100, **meta)
                report = run_standard_neuro_analysis(self.path, self.root, peripheral_npz_path=path)
                task = report["stage_band_modulation"]["task"]
                self.assertNotIn("peripheral_rms_uV", task)
                self.assertAlmostEqual(task["peripheral_rms"], 1.)
                self.assertEqual(task.get("peripheral_unit"), meta.get("unit"))

    def test_unavailable_baseline_is_never_replaced_by_all_samples(self):
        for start, error in [(200, "No usable samples"), (190, "spectrogram frame")]:
            with self.subTest(first_valid=start), self.assertRaisesRegex(ValueError, error):
                np.savez(self.path, **self.signal, sample_clean_mask=np.arange(600) >= start)
                run_standard_neuro_analysis(self.path, self.root)

    def test_absent_sample_mask_is_reported(self):
        np.savez(self.path, **self.signal)
        with patch("brainmu_mcp.analysis.neuro_standard._render_standard_neuro_figure"):
            report = run_standard_neuro_analysis(self.path, self.root)
        self.assertFalse(report["sample_selection"]["sample_clean_mask_applied"])
        self.assertEqual(report["stage_band_modulation"]["task"]["n_used_samples"], 200)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "raw.npz"

    def assess(self, entry="human/eeg"):
        with patch("brainmu_mcp.analysis.preprocessing._render_preprocessing_figure"):
            return assess_and_preprocess_signal(self.source, self.folder, entry=entry)

    def test_tokenizer_keeps_waveform_and_missing_samples(self):
        t = np.arange(512) / 256
        # A common signal with a DC offset makes filtering and CAR observable.
        x = np.tile(30 + 12 * np.sin(2 * np.pi * 10 * t), (5, 1))
        x[0, 40] = np.nan
        x[1, 100] = np.inf
        np.savez(self.source, data=x, fs=256, input_unit="uV", timestamps_s=t + 3.5,
                 impedance_ohms=[1000, 1000, 1000, 1000, 150000])
        report = self.assess()
        self.assertEqual(report["model_input_processing"]["scale_to_volts"], 1e-6)
        expected = (x * 1e-6).astype(np.float32)
        expected[1, 100] = np.nan
        expected[-1] = np.nan
        with np.load(report["outputs"]["brainmu_clean_input_npz"]) as model:
            np.testing.assert_array_equal(model["data"], expected)
            np.testing.assert_array_equal(model["timestamps_s"], t + 3.5)
            np.testing.assert_array_equal(model["good_channel_mask"], [True] * 4 + [False])
            self.assertEqual(model["unit"].item(), "V")
        with np.load(report["outputs"]["clean_neuro_signal_npz"]) as clean:
            mask = clean["sample_clean_mask"]
            self.assertEqual(np.flatnonzero(~mask).tolist(), [40, 100])
            self.assertTrue(np.isnan(clean["data"][:, ~mask]).all())
            np.testing.assert_allclose(clean["data"][:4, mask].mean(axis=0), 0, atol=1e-10)

    def test_missing_stage_does_not_become_suppressed_power(self):
        t = np.arange(2000) / 100
        x = 10 * np.sin(2 * np.pi * 10 * t)
        x[1000:1200] = np.nan
        stages = [{"label": "baseline", "start_s": 0, "end_s": 10},
                  {"label": "gap", "start_s": 10, "end_s": 12}]
        np.savez(self.source, data=x[None], fs=100, unit="uV", stage_json=json.dumps(stages))
        qc = self.assess()
        self.assertEqual(qc["post_preprocessing_quality"]["clean_1s_window_ratio"], 0.9)
        path = qc["outputs"]["clean_neuro_signal_npz"]
        with np.load(path) as clean:
            self.assertEqual(clean["sample_clean_mask"].sum(), 1800)
            self.assertTrue(np.isnan(clean["data"][:, 1000:1200]).all())
        with patch("brainmu_mcp.analysis.neuro_standard._render_standard_neuro_figure"):
            gap = run_standard_neuro_analysis(path, self.folder)["stage_band_modulation"]["gap"]
        self.assertEqual(gap["status"], "insufficient_samples")
        self.assertEqual(gap["bands_pct_change_vs_baseline"], {})
        with self.assertRaisesRegex(ValueError, "No usable samples"):
            run_standard_neuro_analysis(path, self.folder, baseline_window_s=(10, 12))

    def test_low_correlation_alone_keeps_sparse_electrodes(self):
        x = np.random.default_rng(42).normal(size=(8, 6000)) * 10
        x[:4] += np.random.default_rng(512).normal(size=6000) * 12
        np.savez(self.source, fs=100, data=x, unit="uV")
        qc = self.assess("human/ieeg")
        self.assertEqual(qc["raw_quality_metrics"]["n_good_channels"], 8)
        self.assertEqual(len(qc["raw_quality_metrics"]["retained_low_correlation_channels"]), 4)
        with np.load(qc["outputs"]["brainmu_clean_input_npz"]) as model:
            np.testing.assert_allclose(model["data"], x * 1e-6)

    def test_single_channel_mouse_eeg(self):
        t = np.arange(5000) / 250
        x = (1e-4 * np.sin(2 * np.pi * 10 * t)).astype(np.float32)[None]
        np.savez(self.source, data=x, fs=250, unit="V", t_start_s=5., channel_regions=["frontal"],
                 channel_xyz=[[0, 10, 2]], xyz_unit="mm", space="head")
        report = self.assess("mouse/eeg")
        self.assertEqual(report["raw_quality_metrics"]["n_good_channels"], 1)
        with np.load(report["outputs"]["brainmu_clean_input_npz"]) as model:
            np.testing.assert_array_equal(model["data"], x)
            self.assertEqual(model["timestamps_s"][0], 5.)
            np.testing.assert_array_equal(model["channel_regions"], ["frontal"])
            np.testing.assert_array_equal(model["channel_xyz"], [[0, 10, 2]])
            self.assertEqual(model["space"].item(), "head")

    def test_clock_and_channel_metadata(self):
        for key, value in (("timestamps_s", [0, 0]), ("channel_names", ["A", "A"]), ("impedance_ohms", [2000])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                np.savez(self.source, data=np.ones((2, 512)), fs=256, **{key: value})
                self.assess()

    def test_rejected_channel_is_never_restored_as_good(self):
        t = np.arange(512) / 256
        np.savez(self.source, data=np.sin(2 * np.pi * 10 * t)[None], fs=256,
                 unit="µV", impedance_ohms=[200000])
        with self.assertRaisesRegex(ValueError, "No usable EEG channels"):
            self.assess()
        self.assertFalse((self.folder / "brainmu_clean_input.npz").exists())

    def test_unit_heuristic_only_applies_to_unlabelled_input(self):
        x = (10 * np.sin(2 * np.pi * 10 * np.arange(512) / 256))[None]
        np.savez(self.source, data=x, fs=256, unit="V")
        with self.assertRaisesRegex(ValueError, "No usable EEG channels"):
            self.assess()
        for metadata in ({}, {"unit": "µV"}):
            with self.subTest(metadata=metadata):
                np.savez(self.source, data=x, fs=256, **metadata)
                report = self.assess()
                self.assertEqual(report["auto_rescaled_from_uV_to_V"], not metadata)
                with np.load(report["outputs"]["brainmu_clean_input_npz"]) as model:
                    np.testing.assert_array_equal(model["data"], (x * 1e-6).astype(np.float32))

    def test_low_correlation_keeps_other_exclusions(self):
        x = np.random.default_rng(4).normal(0, 1e-5, size=(10, 4096))
        x[-1] = np.nan
        np.savez(self.source, data=x, fs=256, unit="V", impedance_ohms=[50000] * 8 + [150000, 50000])
        report = self.assess()
        with np.load(report["outputs"]["brainmu_clean_input_npz"]) as model:
            np.testing.assert_array_equal(model["good_channel_mask"], [True] * 8 + [False, False])
            self.assertTrue(np.isnan(model["data"][-2:]).all())
        self.assertEqual(len(report["raw_quality_metrics"]["retained_low_correlation_channels"]), 8)
