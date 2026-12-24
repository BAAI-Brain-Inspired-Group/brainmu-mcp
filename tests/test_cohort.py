"""Cohort reports and source rows must describe the data used for prediction."""
import json
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_rosetta

from brainmu_mcp.analysis.cohort import Cohort, _collect, _design, evaluate_cohort


class CohortReportTests(unittest.TestCase):
    def setUp(self):
        fixture = test_rosetta.RosettaTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.cohort()
        self.root = fixture.root

    def evaluate(self, name, **options):
        return evaluate_cohort(self.root, dict({"scheme": "subject", "event_type": "cue"}, **options),
                               self.root / name)

    def add_stats(self):
        """The second segment has twice as many time patches. Each segment counts once."""
        for folder in (self.root / "sessions").glob("p*-*"):
            person = int(folder.name[1])
            test = folder.name.endswith("test")
            metadata = folder / "token_metadata.json"
            meta = json.loads(metadata.read_text())
            meta["tokens"]["eeg"]["segment_stats"] = {"member": "<sample_id>.stats.json"}
            metadata.write_text(json.dumps(meta))
            if folder.name == "p0-train":
                channels = folder / "channels.json"
                values = json.loads(channels.read_text())
                values[1]["is_bad_session"] = True
                channels.write_text(json.dumps(values))
            with tarfile.open(folder / "x.tar", "a") as tar:
                for j in range(4):
                    v = person * 2 + j
                    test_rosetta._add(tar, f"e{j}.stats.json", [dict(
                        start_token_index=a, end_token_index=b, start_sample_index=2*a, end_sample_index=min(2*b, 5),
                        mean=[v + d, j + 10 * test, 1e-14 * v], scale=[v + d, j, 1.])
                        for a, b, d in [(0, 1, 0), (1, 3, 6)]])

    def test_segment_pooling_expressions_and_predictions(self):
        from sklearn.linear_model import RidgeClassifier

        self.add_stats()
        names = ["segment_stats", "segment_scale", "segment_mean", "segment_log_scale",
                 "ids+codevec", "codevec+segment_scale", "spatial+segment_stats", "ids+codevec+segment_stats"]
        report = self.evaluate("readouts", windows_s={"full": [0., 1.25]}, representations=names)
        self.assertEqual(list(report["features"]), names)
        self.assertIn("distinct", report["segment_pooling"])
        self.assertEqual(set(report["windows"]["full"]["scores"]), set(names))
        # Reconstruct the expected matrices independently from the fixture's codebook and segment values.
        with np.load(report["predictions_path"]) as z:
            person = np.array([int(s[1]) for s in z["subject_id"]])
            test = z["split"] == "test"
            j = np.array([int(s[1]) for s in z["trial_id"]])
            v = person * 2 + j
            b = np.where((person == 0) & ~test, np.nan, j + 10. * test)
            means = np.column_stack((v + 3., b, v * 1e-14))
            log_scale = np.column_stack(((np.log1p(v) + np.log1p(v + 6)) / 2,
                                         np.where(np.isnan(b), np.nan, np.log1p(j))))
            code = np.tile(np.eye(4)[j % 2 + 2 * (person % 2)], (1, 8))
            stats = np.column_stack((means, log_scale))
            for fold in range(4):
                tr, te = z[f"train_rows_{fold}"], z[f"test_rows_{fold}"]
                blocks = []
                for block in (code, code, stats):
                    x = np.where(np.isnan(block), np.nanmean(block[tr], axis=0), block)
                    x = (x - x[tr].mean(axis=0)) / x[tr].std(axis=0)
                    blocks.append(x / np.sqrt(3 * x.shape[1]))
                design = np.column_stack(blocks)
                model = RidgeClassifier(class_weight="balanced", solver="svd").fit(design[tr], z["labels"][tr])
                np.testing.assert_array_equal(z["w0_pred_ids+codevec+segment_stats"][te], model.predict(design[te]))

    def test_prediction_rows_match_features_when_every_test_row_changes_position(self):
        # Reverse both subject and trial order. All 32 labels would be wrong in concatenated test order.
        folds = [(np.setdiff1d(np.arange(32), rows), rows) for rows in np.arange(32)[::-1].reshape(4, 8)]
        with patch("brainmu_mcp.analysis.cohort._folds", return_value=folds):
            report = self.evaluate("reverse", representations=["codevec"], export_features=True)
        with np.load(report["predictions_path"]) as z:
            expected = np.tile(["0", "1"], 16)
            np.testing.assert_array_equal(z["labels"], expected)
            np.testing.assert_array_equal(z["w0_pred_codevec"], expected)
            np.testing.assert_array_equal(z["w0_X_codevec"][:, :4].argmax(axis=1) % 2, expected.astype(int))
            np.testing.assert_array_equal(z["fold"], np.repeat([3, 2, 1, 0], 8))
            self.assertNotIn("w0_labels", z)
            self.assertNotIn("prediction_observation_row", z)

    def test_masked_subject_statistics_and_sparse_design(self):
        from scipy import sparse

        self.add_stats()
        cfg = Cohort(scheme="subject", subject_label="group")
        _, features, *_ = _collect(self.root, ["p0-train", "p0-test", "p1-train"], cfg, None, None,
                                   {"segment_mean", "segment_scale", "segment_log_scale", "ids"})
        np.testing.assert_allclose(features["segment_mean"][0], [4.5, 11.5, 1.5e-14], atol=0.)
        np.testing.assert_allclose(features["segment_scale"][1], [6.5, 1.5, 1.])
        expected = np.log1p(np.array([0, 1, 2, 3, 6, 7, 8, 9])).mean()
        self.assertAlmostEqual(features["segment_log_scale"][0, 0], expected)
        self.assertTrue(sparse.issparse(features["ids"]))

        # An entirely missing training column and a constant training column carry no weight.
        raw = np.array([[1., np.nan, 0.], [np.nan, np.nan, 0.], [3., np.nan, 0.],
                        [np.nan, 4., 5.], [200., 8., 5.]])
        data = {"ids": sparse.eye(5, format="csr"), "segment_mean": raw}
        fit, held = _design(data, ("ids", "segment_mean"), np.arange(3), np.arange(3, 5))
        self.assertTrue(sparse.issparse(fit))
        variances = fit.toarray().var(axis=0)
        np.testing.assert_allclose(variances, [1/6, 1/6, 1/6, .5])
        np.testing.assert_allclose(held.toarray()[:, -1], [2., 200.] / np.sqrt(4/3))

    def test_signal_controls_can_be_combined_on_matched_windows(self):
        rng = np.random.default_rng(817)
        for folder in (self.root / "sessions").glob("p*-*"):
            np.savez(self.root / (folder.name + ".npz"), session_id=folder.name, fs=100.,
                     channel_names=["A", "B", "C"], data=rng.normal(size=(3, 800)))
        names = ["bandpower+temporal", "ids+bandpower", "spatiotemporal+temporal"]
        cfg = dict(scheme="subject", event_type="cue", time_bins=2, representations=names, control_dir=str(self.root))
        report = evaluate_cohort(self.root, cfg, self.root / "control", raw_dir=self.root)
        self.assertTrue(report["signal_bandpower_computed"])
        self.assertEqual(set(report["windows"]["event"]["scores"]), set(names))
        self.assertEqual(report["validation"]["folds_sha256"], self.evaluate("base")["validation"]["folds_sha256"])

    def test_incompatible_components_and_channel_layouts(self):
        for expressions, message in [
            ([], "at least one"),
            (["segment_stats+segment_mean"], "Use segment_stats"),
            (["ids+codevec", "codevec+ids"], "distinct"),
            (["codevec+segment_mean"], "No segment_stats"),
            (["bandpower+ids"], "clean_npz_path"),
            (["temporal"], "control_dir"),
            (["spatiotemporal"], "time_bins"),
        ]:
            with self.subTest(expressions), self.assertRaisesRegex(ValueError, message):
                self.evaluate("invalid", representations=expressions)
        self.add_stats()
        path = self.root / "sessions/p0-test/channels.json"
        channels = json.loads(path.read_text())
        channels[1]["physical_unit"] = "uV"
        path.write_text(json.dumps(channels))
        with self.assertRaisesRegex(ValueError, "channel layout differs in p0-test"):
            self.evaluate("invalid", representations=["ids+segment_mean"])
        self.assertFalse((self.root / "invalid").exists())

    def test_predictions_identify_sources_and_actual_train_test_sessions(self):
        report = self.evaluate("new_people", time_bins=2)
        self.assertFalse(report["signal_bandpower_computed"])
        individual = report["windows"]["event"]["subject_summary"]
        self.assertEqual((individual["complete_class_coverage"], individual["total"]), (4, 4))
        self.assertEqual(set(individual["scores"]), set(report["features"]))
        self.assertEqual(set(report["features"]), {"frequency", "mean", "spatial", "spatiotemporal"})
        self.assertIn("histogram", report["features"]["frequency"])
        self.assertEqual(json.loads(Path(report["report_path"]).read_text())["validation"], report["validation"])
        check = report["validation"]
        self.assertEqual(check["method"], "GroupKFold by subject")
        self.assertTrue(check["subjects_disjoint_in_every_fold"])
        self.assertTrue(check["sessions_disjoint_in_every_fold"])
        self.assertEqual(check["test_subjects_per_fold"], [1, 1, 1, 1])
        with np.load(report["predictions_path"]) as z:
            np.testing.assert_array_equal(z["source_observation_row"], np.arange(32))
            for key in ("session_id", "trial_id", "labels"):
                np.testing.assert_array_equal(z[key], z["source_" + key])
            np.testing.assert_array_equal(z["observation_id"],
                                          [f"{s}/{t}" for s, t in zip(z["session_id"], z["trial_id"])])
            for number in range(check["fold_count"]):
                test = set(z["session_id"][z[f"test_rows_{number}"]])
                train = set(z["session_id"][z[f"train_rows_{number}"]])
                self.assertEqual(test, set(z["session_id"][z["fold"] == number]))
                self.assertEqual(train, set(z["session_id"]) - test)
                self.assertEqual((len(train), len(test)), (6, 2))
        other = self.evaluate("by_session", scheme="session")["validation"]
        self.assertFalse(other["subjects_disjoint_in_every_fold"])
        self.assertEqual(other["fold_count"], 5)
        self.assertEqual(check["observations_sha256"], other["observations_sha256"])
        self.assertNotEqual(check["folds_sha256"], other["folds_sha256"])
        subset = self.evaluate("subset", session_ids=["p0-train", "p1-train"])["validation"]
        self.assertNotEqual(check["observations_sha256"], subset["observations_sha256"])

    def test_subject_pooling_and_named_splits(self):
        report = self.evaluate("subjects", subject_label="group")
        self.assertIn("StratifiedKFold", report["validation"]["method"])
        with np.load(report["predictions_path"]) as z:
            rows = z["source_observation_row"]
            np.testing.assert_array_equal(np.bincount(rows), [8] * 4)
            np.testing.assert_array_equal(z["observation_id"][rows], z["source_subject_id"])
            np.testing.assert_array_equal(z["labels"][rows], z["source_labels"])
        original = self.evaluate("original", scheme="original", test_split="test")
        self.assertFalse(original["validation"]["subjects_disjoint_in_every_fold"])
        self.assertTrue(original["validation"]["sessions_disjoint_in_every_fold"])
        with np.load(original["predictions_path"]) as z:
            train = z["source_split"] == "train"
            np.testing.assert_array_equal(z["fold"] == -1, train)
            np.testing.assert_array_equal(z["w0_pred_mean"] == "", train)
            np.testing.assert_array_equal(z["train_rows_0"], np.flatnonzero(train))
            np.testing.assert_array_equal(z["test_rows_0"], np.flatnonzero(~train))

    def test_token_selection_and_encoding_context_are_separate(self):
        base = self.evaluate("whole")
        self.assertIsNone(base["windows"]["event"]["timing"]["context_ends_after_window"])
        # Provide the segment clock for one session only. Each segment ends at 1.25 s.
        folder = self.root / "sessions/p0-train"
        metadata = folder / "token_metadata.json"
        meta = json.loads(metadata.read_text())
        meta["tokens"]["eeg"]["segment_stats"] = {"member": "<sample_id>.stats.json"}
        metadata.write_text(json.dumps(meta))
        with tarfile.open(folder / "x.tar", "a") as tar:
            for j in range(4):
                test_rosetta._add(tar, f"e{j}.stats.json", [dict(
                    start_token_index=0, end_token_index=3, start_sample_index=0, end_sample_index=5,
                    mean=[0., 0., 0.], scale=[1., 1., 1.])])
        report = self.evaluate("parts", windows_s={"early": [0., .4], "late": [.5, 1.]})
        self.assertEqual(base["validation"]["folds_sha256"], report["validation"]["folds_sha256"])
        early = report["windows"]["early"]["timing"]
        self.assertEqual(early["token_ends_after_window"], 32)
        self.assertEqual(early["context_known"], 4)
        self.assertEqual(early["context_ends_after_window"], 4)
        self.assertAlmostEqual(early["max_context_overrun_s"], .85)
        with np.load(report["predictions_path"]) as z:
            np.testing.assert_allclose(z["source_event_bounds_s"][:2], [[0, 1], [2, 3]])
            np.testing.assert_allclose(z["w0_source_window_bounds_s"][1], [2., 2.4])
            np.testing.assert_allclose(z["w0_source_token_bounds_s"][1], [2., 2.5])
            np.testing.assert_allclose(z["w1_source_token_bounds_s"][1], [2.5, 3.])
            np.testing.assert_allclose(z["w0_source_context_bounds_s"][1], [2., 3.25])
            self.assertTrue(np.isnan(z["w0_source_context_bounds_s"][4:]).all())

    def test_errors_identify_scope_without_publishing_partial_results(self):
        with self.assertRaisesRegex(ValueError, "Window 'outside'.*empty_windows"):
            self.evaluate("bad_window", windows_s={"inside": [0, .5], "outside": [2, 4]})
        self.assertFalse((self.root / "bad_window").exists())
        with patch("numpy.savez_compressed", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.evaluate("failed_write")
        self.assertEqual(list((self.root / "failed_write").iterdir()), [])
        (self.root / "sessions/p1-test/x.tar").unlink()
        with self.assertRaisesRegex(ValueError, "1 of 8.*local_session_ids.*cohort.session_ids"):
            self.evaluate("partial")
        self.assertFalse((self.root / "partial").exists())
