"""Reuse cohort observations and their original folds without reopening the archive."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import test_cohort

from brainmu_mcp.analysis.cohort import predict_cohort
from brainmu_mcp.analysis.readouts import compare_neural_representations as compare


class CohortReuseTests(unittest.TestCase):
    def setUp(self):
        fixture = test_cohort.CohortReportTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.add_stats()
        self.root = fixture.root
        self.evaluate = fixture.evaluate

    def test_masked_features_sparse_ids_and_held_out_predictions(self):
        names = ["ids", "ids+segment_stats"]
        original = self.evaluate("original", scheme="within_subject", test_split="test",
                                 representations=names, export_features=True, baseline="ids")
        path = original["features_npz_path"]
        self.assertEqual(path, original["predictions_path"])
        fields = original["reusable_features"]["windows"]["event"]
        self.assertEqual(fields["ids"]["format"], "csr")
        output = self.root / "reused.npz"
        result = compare(features_npz_path=path, representations=names + ["segment_mean"],
                         output_npz_path=output, baseline="ids")
        self.assertEqual(result["aggregation"], "mean_subject_BA")
        self.assertEqual(result["folds_sha256"], original["folds_sha256"])
        self.assertEqual([row["prediction_source"] for row in result["scores"]], ["saved", "saved", "fit"])
        window = original["windows"]["event"]
        for saved, current in zip(window["folds"], result["cv"]["folds"]):
            self.assertEqual(current["subject_id"], saved["subject_id"])
            for name, score in saved["scores"].items():
                self.assertEqual(current["scores"][name], score)
        summary = compare(features_npz_path=output)
        self.assertEqual(summary["selection"]["scheme"], "within_subject")
        self.assertEqual(summary["dataset"], original["dataset"])
        self.assertEqual(summary["input_path"], path)
        with np.load(path) as z, np.load(output) as out:
            np.testing.assert_array_equal(np.diff(z[fields["ids"]["key"] + "_indptr"]), [8] * 32)
            means = z[fields["segment_mean"]["key"]][:, :3]
            np.testing.assert_array_equal(np.isnan(means[:, 1]), z["session_id"] == "p0-train")
            test = z["split"] == "test"
            np.testing.assert_array_equal(out["fold"] == -1, ~test)
            for key in ("observation_id", "trial_id", "session_id", "labels", "fold"):
                np.testing.assert_array_equal(out[key], z[key])
            for i in range(4):
                for key in (f"train_rows_{i}", f"test_rows_{i}"):
                    np.testing.assert_array_equal(out[key], z[key])
                np.testing.assert_array_equal(z[f"train_rows_{i}"], np.flatnonzero(z["session_id"] == f"p{i}-train"))
            for score in result["scores"][:2]:
                name = score["representation"]
                self.assertEqual(score["balanced_accuracy"], window["scores"][name])
                self.assertEqual(score["minus_baseline"]["balanced_accuracy"],
                                 window["score_minus_baseline"].get(name, 0))
                expected = z[window["prediction_keys"][name]]
                np.testing.assert_array_equal(out[score["prediction_key"]], expected)

    def test_inspect_predictions_without_exported_features(self):
        path = self.evaluate("preview", scheme="original", test_split="test")["predictions_path"]
        summary = compare(features_npz_path=path)
        self.assertEqual((summary["n_observations"], summary["n_test"]), (32, 16))
        self.assertNotIn("features_npz_path", summary)
        self.assertEqual(summary["windows"], {"event": []})
        with np.load(path) as z:
            self.assertEqual(len(np.unique(z["observation_id"])), 32)
            for row in summary["scores"]:
                self.assertEqual(row["prediction_source"], "saved")
                np.testing.assert_array_equal(z[row["prediction_key"]] != "", z["fold"] >= 0)
        with self.assertRaisesRegex(ValueError, "export_features"):
            compare(features_npz_path=path, representations=["ids+codevec"])

    def test_default_aliases_reuse_selected_window_and_fit_only_new_expression(self):
        report = self.evaluate("parts", windows_s={"early": [0., .4], "late": [.5, 1.]}, export_features=True)
        path = report["features_npz_path"]
        summary = compare(features_npz_path=path)
        self.assertEqual({(row["window"], row["representation"], row["prediction_key"])
                          for row in summary["scores"]},
                         {(w, name, f"w{i}_pred_{key}") for i, w in enumerate(("early", "late"))
                          for name, key in (("codevec", "mean"), ("ids", "frequency"))})
        output = self.root / "late.npz"
        with patch("brainmu_mcp.analysis.cohort.predict_cohort", wraps=predict_cohort) as fit:
            result = compare(features_npz_path=path, feature_window="late", baseline="codevec",
                             representations=["ids", "codevec+ids"], output_npz_path=output)
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[1], ["codevec", "ids"])
        self.assertEqual({row["representation"]: row["prediction_source"] for row in result["scores"]},
                         {"codevec": "saved", "ids": "saved", "codevec+ids": "fit"})
        expected = report["windows"]["late"]["subject_summary"]["scores"]["mean"]["by_subject"]
        self.assertEqual(len(expected), 4)
        self.assertEqual(result["scores"][0]["by_subject"], expected)
        self.assertEqual(compare(features_npz_path=output)["scores"][0]["by_subject"], expected)
        with np.load(path) as z, np.load(output) as out:
            for key in ("source_observation_row", "source_sample_start_s", "source_event_bounds_s"):
                np.testing.assert_array_equal(out[key], z[key])
            for key in ("source_window_bounds_s", "source_token_bounds_s", "source_context_bounds_s"):
                np.testing.assert_array_equal(out[key], z["w1_" + key])

    def test_subject_rows_map_back_to_every_trial(self):
        orig = self.evaluate("people", subject_label="group", representations=["ids"], export_features=True)
        output = self.root / "reuse.npz"
        result = compare(features_npz_path=orig["features_npz_path"], representations=["ids"], output_npz_path=output)
        with np.load(orig["features_npz_path"]) as z, np.load(output) as out:
            self.assertEqual(len(out["observation_id"]), 4)
            np.testing.assert_array_equal(out["observation_id"], out["subject_id"])
            by_id = dict(zip(out["subject_id"], out[result["scores"][0]["prediction_key"]]))
            predicted = [by_id[s] for s in z["source_subject_id"]]
            np.testing.assert_array_equal(predicted, z["w0_pred_ids"][z["source_observation_row"]])

    def test_shuffled_regression_target_and_external_predictor(self):
        path = self.evaluate("events", export_features=True, representations=["ids"])["features_npz_path"]
        with np.load(path) as z:
            ids = z["observation_id"]
        motion = np.arange(len(ids), dtype=float)
        y = 7. - 2. * motion
        target, paired, output = (self.root / f"{name}.npz" for name in ("target", "motion", "reuse"))
        np.savez(target, observation_id=ids[::-1], targets=y[::-1])
        np.savez(paired, observation_id=ids, motion=motion)
        with self.assertRaisesRegex(ValueError, "paired_npz_paths.*motion.npz.*targets.*motion"):
            compare(features_npz_path=path, paired_npz_paths={"motion": paired}, representations=["motion"])
        np.savez(paired, observation_id=np.roll(ids, 3), targets=np.roll(motion, 3))
        result = compare(features_npz_path=path, task_type="regression", targets_npz_path=target,
                         paired_npz_paths={"motion": paired}, representations=["motion", "ids+motion"],
                         output_npz_path=output, export_features=True)
        with np.load(output) as out:
            np.testing.assert_array_equal(out["targets"], y)
            np.testing.assert_array_equal(out["X_motion"][:, 0], motion)
            pred = out[result["scores"][0]["prediction_key"]]
            for i, train in enumerate(out["fold_train"]):
                test = out["fold"] == i
                # One standardized column has training sum of squares n. Ridge alpha is 1.
                mean, n = y[train].mean(), train.sum()
                np.testing.assert_allclose(pred[test], mean + (y[test] - mean) * n / (n + 1))
            self.assertAlmostEqual(result["scores"][0]["pearson_r"], np.corrcoef(pred, y)[0, 1])

        # Swapping the outcome is safe only if the saved copy of that measurement is unused.
        compare(features_npz_path=output, targets_npz_path=paired, representations=["ids"])
        for options in (dict(representations=["motion"]), dict(representations=["ids+motion"]),
                        dict(representations=["ids"], baseline="motion")):
            with self.assertRaisesRegex(ValueError, "separate files.*motion"):
                compare(features_npz_path=output, targets_npz_path=paired, **options)

    def test_physical_units_preserve_predictions_and_legacy_fits_are_recomputed(self):
        path = self.evaluate("events", export_features=True, representations=["ids"])["features_npz_path"]
        with np.load(path) as z:
            ids, labels = z["observation_id"], z["labels"]
        rng = np.random.default_rng(8)
        noise = rng.normal(size=len(ids))
        signal = labels.astype(float) + .2 * rng.normal(size=len(ids))
        for unit, factor in [("pT", 1.), ("T", 1e-12)]:
            measurement, output = self.root / f"{unit}.npz", self.root / f"prediction_{unit}.npz"
            np.savez(measurement, observation_id=ids, targets=np.column_stack([noise, factor * signal]))
            compare(features_npz_path=path, paired_npz_paths={"sensors": measurement}, representations=["sensors"],
                    export_features=True, output_npz_path=output)
            with np.load(output) as z:
                np.testing.assert_array_equal(z["sensors_cohort"], labels)
                saved = dict(z)

        # Reuse the feature arrays, but never mix predictions from the absolute variance cutoff with new fits.
        info, report = (json.loads(saved[key].item()) for key in ("feature_info_json", "readout_json"))
        del info["scaling"], report["reusable_features"]["scaling"]
        legacy = self.root / "legacy.npz"
        np.savez(legacy, **dict(saved, feature_info_json=json.dumps(info), readout_json=json.dumps(report)))
        result = compare(features_npz_path=legacy, representations=["sensors"])
        self.assertEqual(result["scores"][0]["prediction_source"], "fit")

    def test_window_selection_and_row_integrity(self):
        orig = self.evaluate("parts", windows_s={"early": [0., .4], "late": [.5, 1.]},
                             representations=["ids"], export_features=True)
        path = orig["features_npz_path"]
        with self.assertRaisesRegex(ValueError, "feature_window"):
            compare(features_npz_path=path, representations=["ids"])
        args = dict(feature_window="late", representations=["ids"])
        with np.load(path) as z:
            saved = dict(z)
        other = self.root / "other.npz"
        for key, error in (("train_rows_0", "membership"), ("observation_id", "order")):
            np.savez(other, **{**saved, key: saved[key][::-1]})
            with self.assertRaisesRegex(ValueError, error):
                compare(features_npz_path=other, **args)
        ids = saved["observation_id"].copy()
        ids[0] = ids[1]
        np.savez(other, observation_id=ids, labels=saved["labels"])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            compare(features_npz_path=path, targets_npz_path=other, **args)

    def test_changing_the_outcome_preserves_subject_weighting(self):
        orig = self.evaluate("classification", scheme="within_subject", test_split="test",
                             representations=["ids"], export_features=True)
        path = orig["features_npz_path"]
        numeric, classes, intermediate = (self.root / f"{n}.npz" for n in ("velocity", "task", "regression"))
        with np.load(path) as z:
            ids = z["observation_id"]
            np.savez(numeric, observation_id=ids, targets=np.arange(len(ids), dtype=float))
            np.savez(classes, observation_id=ids, labels=(z["labels"] == z["labels"][0]).astype(int))
        compare(features_npz_path=path, targets_npz_path=numeric, representations=["ids"],
                task_type="regression", export_features=True, output_npz_path=intermediate)
        result = compare(features_npz_path=intermediate, targets_npz_path=classes,
                         task_type="classification", representations=["ids"])
        self.assertEqual(result["aggregation"], "mean_subject_BA")
        self.assertEqual(result["scores"][0]["balanced_accuracy"], orig["windows"]["event"]["scores"]["ids"])
