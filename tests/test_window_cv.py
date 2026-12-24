"""Regression tests for window alignment and out-of-fold estimates, without weights."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from brainmu_mcp.analysis.decoding_suite import _descriptive_similarity, run_multivariable_decoding
from brainmu_mcp.analysis.probe import (
    _block_cv_ridge_cosine,
    _cv_predict,
    _lag_profile,
    _linear_cka,
    _load_neural_features,
    analyze_neural_probe,
)
from brainmu_mcp.analysis.window_cv import check_alignment, cohort_splits, make_window_cv
from brainmu_mcp.representations.alignment import pool_samples


def windows(n, stride=0.5, duration=2.0):
    starts = np.arange(n) * stride
    return np.column_stack((starts, starts + duration))


class CohortTests(unittest.TestCase):
    def test_subject_stratification_uses_people_as_observations(self):
        people = list("abcdefgh")
        labels = np.array(["A"] * 3 + ["B"] * 5)
        folds = cohort_splits(people, people, [""] * 8, scheme="subject", labels=labels)
        self.assertEqual(len(folds), 3)
        for tr, te in folds:
            self.assertEqual(set(labels[tr]), {"A", "B"})
            self.assertEqual(np.sum(labels[te] == "A"), 1)
        with self.assertRaisesRegex(ValueError, "per subject"):
            cohort_splits(["a"] * 8, people, [""] * 8, scheme="subject", labels=labels)
        with self.assertRaisesRegex(ValueError, "two subjects"):
            cohort_splits(people, people, [""] * 8, scheme="subject", labels=["A"] + ["B"] * 7)

    def test_group_folds_hold_out_every_row_once(self):
        subjects = np.repeat(["a", "b", "c"], 4)
        sessions = np.repeat(list("ABCDEF"), 2)
        for scheme, groups, count in [("subject", subjects, 3), ("session", sessions, 5)]:
            folds = cohort_splits(subjects, sessions, [""] * 12, scheme=scheme)
            self.assertEqual(len(folds), count)
            np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(12))
            for tr, te in folds:
                self.assertEqual(len(tr) + len(te), 12)
                self.assertTrue(set(groups[tr]).isdisjoint(groups[te]))

    def test_exact_source_splits_and_training_population(self):
        # Shuffled rows, another validation split and one training-only subject.
        subjects = ["b", "a", "b", "c", "a", "a", "b"]
        sessions = ["b2", "a1", "b1", "c1", "a2", "a3", "b2"]
        labels = ["val/day", "train", "train", "train", "val/day", "val/other", "val/day"]
        for scheme, expected in [
            ("original", [([1, 2, 3], [0, 4, 6])]),
            ("within_subject", [([1], [4]), ([2], [0, 6])]),
            ("cross_subject", [([2, 3], [4]), ([1, 3], [0, 6])]),
        ]:
            folds = cohort_splits(subjects, sessions, labels, scheme=scheme, test_split="val/day")
            self.assertEqual([(a.tolist(), b.tolist()) for a, b in folds], expected)

    def test_invalid_cohort_never_falls_back_to_a_different_scheme(self):
        for people, sessions, scheme, test in [
            (["a", None], ["1", "2"], "subject", None),
            ([" ", "b"], ["1", "2"], "subject", None),
            (["a", "b"], ["1"], "session", None),
            (["a", "b"], ["1", "1"], "subject", None),
            (["a", "a"], ["1", "2"], "subject", None),
            (["a", "a"], ["1", "1"], "original", "test"),
            (["a", "a"], ["1", "1"], "within_subject", "test"),
            (["a", "b"], ["1", "2"], "within_subject", "test"),
            (["a", "a"], ["1", "2"], "cross_subject", "test"),
            (["a", "b"], ["1", "2"], "original", "train"),
            (["a", "b"], ["1", "2"], "original", None),
            (["a", "b"], ["1", "2"], "original", "missing"),
            (["a", "b"], ["1", "2"], "other", "test"),
        ]:
            with self.subTest(people=people, sessions=sessions, scheme=scheme, test=test), self.assertRaises(ValueError):
                cohort_splits(people, sessions, ["train", "test"], scheme=scheme, test_split=test)


class WindowTests(unittest.TestCase):
    def test_purge_keeps_every_test_row_and_removes_only_overlaps(self):
        # Contiguous groups on a single clock. A short tail must not
        # change the stride or cause test examples to be dropped.
        for n in (49, 66):
            t = windows(n) + 0.005
            t[:, 1] = np.minimum(t[:, 1], t[-1, 0] + 0.8)
            groups = np.floor(np.linspace(0, 5 - 1e-9, n)).astype(int)
            cv = make_window_cv(t, groups)
            self.assertTrue(cv.summary["overlapping_windows"])
            self.assertEqual(cv.summary["median_stride_s"], 0.5)
            self.assertEqual(sum(f["purged"] for f in cv.summary["folds"]), 24)
            np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in cv.splits])), np.arange(n))
            for tr, te in cv.splits:
                self.assertFalse(set(groups[tr]) & set(groups[te]))
                disjoint = (t[:, 1] <= t[te, 0].min() + 1e-6) | (t[:, 0] >= t[te, 1].max() - 1e-6)
                np.testing.assert_array_equal(tr, np.flatnonzero(disjoint))

    def test_purge_handles_gaps_nested_intervals_and_touching_endpoints(self):
        t = windows(18, stride=1, duration=1)
        t[0, 1] = 3.5
        groups = np.arange(18) % 3
        groups[1] = groups[0]
        for tr, te in make_window_cv(t, groups).splits:
            expected = [i for i, (a, b) in enumerate(t) if all(b <= t[j, 0] or a >= t[j, 1] for j in te)]
            np.testing.assert_array_equal(tr, expected)

    def test_repeated_clocks_use_recordings_for_purging_lags_and_controls(self):
        ids = np.repeat(["one", "two"], 12)
        times = np.tile(windows(12), (2, 1))
        with self.assertRaisesRegex(ValueError, "recording_ids"):
            make_window_cv(times)
        cv = make_window_cv(times, recording_ids=ids)
        for tr, te in cv.splits:
            self.assertEqual(len(tr), 12)
            self.assertFalse(set(ids[tr]) & set(ids[te]))
        for order in cv.shifts(3):
            np.testing.assert_array_equal(ids, ids[order])
        for step in (-1, 0, 1):
            left, right = cv.lag_pairs(step)
            self.assertEqual(len(left), 24 - 2 * abs(step))
            np.testing.assert_array_equal(ids[left], ids[right])

    def test_invalid_clock_and_unusable_splits(self):
        with self.assertRaisesRegex(ValueError, "end > start"):
            make_window_cv(windows(6, duration=0))
        with self.assertRaisesRegex(ValueError, "after excluding"):
            make_window_cv(windows(8, duration=10))
        with self.assertRaisesRegex(ValueError, "groups"):
            make_window_cv(windows(8), groups=np.zeros(7))
        t = windows(6) + 1_700_000_000
        with self.assertRaisesRegex(ValueError, "row 0"):
            check_alignment(t, t + 0.25)

    def test_lag_handles_short_tail_and_irregular_clock(self):
        t = windows(16)
        t[-1, 1] -= 0.5
        scores, details = _lag_profile(t, t, make_window_cv(t), 2)
        self.assertIn("+0.50s (step +1)", scores)
        step = next(row for row in details if row["step"] == 1)
        self.assertEqual((step["min_s"], step["max_s"], step["pairs"]), (0.25, 0.5, 15))

    def test_control_limit_and_fold_isolation(self):
        rng = np.random.default_rng(0)
        cv = make_window_cv(windows(24))
        self.assertEqual(len(list(cv.shifts(2))), 2)
        x, y = rng.normal(size=(24, 48)), rng.normal(size=(24, 2))
        test = cv.splits[0][1]
        original = _cv_predict(x, y, cv)
        y[test] += 100
        np.testing.assert_allclose(_cv_predict(x, y, cv)[test], original[test])

    def test_predefined_shift_preserves_recording_and_fold(self):
        recordings = np.repeat([0, 1], 12)
        fold = np.tile(np.repeat([-1, 2, 9], 4), 2)
        cv = make_window_cv(windows(24, duration=0.5), recording_ids=recordings, fold=fold)
        for order in cv.shifts(2):
            np.testing.assert_array_equal(fold[order], fold)
            np.testing.assert_array_equal(recordings[order], recordings)
            self.assertTrue((order != np.arange(len(order))).all())
        fold[0] = 8
        cv = make_window_cv(windows(24, duration=0.5), recording_ids=recordings, fold=fold)
        with self.assertRaisesRegex(ValueError, "per predefined fold"):
            list(cv.shifts(2))

    def test_multioutput_cosine_and_r2_exclude_training_only_rows(self):
        rng = np.random.default_rng(47)
        cv = make_window_cv(windows(16), fold=np.repeat([-1, 5], 8))
        x, y = rng.normal(size=(16, 5)), rng.normal(size=(16, 3))
        # Three windows immediately before the boundary overlap the test interval.
        scaler = StandardScaler().fit(x[:5])
        model = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(scaler.transform(x[:5]), y[:5])
        prediction = model.predict(scaler.transform(x[8:]))
        center = y[:5].mean(axis=0)
        a, b = y[8:] - center, prediction - center
        cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        np.testing.assert_allclose(_block_cv_ridge_cosine(x, y, cv),
                                   [cosine.mean(), r2_score(y[8:], prediction)])
        self.assertTrue(np.isnan(_cv_predict(x, y, cv)[:8]).all())

    def test_metrics_are_invariant_to_physical_units_and_handle_zero_norm(self):
        cv = make_window_cv(windows(32, 1, 1))
        y = np.random.default_rng(15).normal(size=(32, 2))
        for width in (2, 64):  # Feature-space and sample-space CKA
            x = np.pad(y, ((0, 0), (0, width - 2)))
            for factor in (1., 1e-6, 1e-12):
                self.assertAlmostEqual(_linear_cka(x, y * factor), 1.)
                cosine, r2 = _block_cv_ridge_cosine(x, y * factor, cv)
                self.assertAlmostEqual(cosine, 1., places=6)
                self.assertGreater(r2, .999)
            self.assertEqual(_linear_cka(x, np.full_like(y, 1e-12)), 0.)
        self.assertEqual(_block_cv_ridge_cosine(np.zeros_like(y), y, cv)[0], 0.)

    def test_joint_geometry_preserves_small_physical_measurements(self):
        x = np.random.default_rng(8).normal(size=(32, 4))
        tesla = x[:, 0] * 1e-12
        remaining = x[:, 1:]
        self.assertEqual(_descriptive_similarity(x, {"sensor": x[:, 0], "other": remaining}),
                         _descriptive_similarity(x, {"sensor": tesla, "other": remaining}))

    def test_pooling_does_not_share_boundaries_or_invent_missing_frames(self):
        pooled, counts = pool_samples(np.array([[1.], [2.]]), np.array([0., 1.]), windows(3, 1, 1))
        np.testing.assert_array_equal(counts, [1, 1, 0])
        np.testing.assert_array_equal(pooled[:, 0], [1, 2, np.nan])

    def test_cka_on_wide_features_matches_feature_space_formula(self):
        rng = np.random.default_rng(8)
        x, y = rng.normal(size=(12, 64)), rng.normal(size=(12, 128))
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        expected = np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))
        self.assertAlmostEqual(_linear_cka(x, y), expected)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.t = windows(16)
        self.y = np.sin(np.arange(len(self.t)))
        self.target = self.root / "target.npz"
        self.out = self.root / "report"
        rng = np.random.default_rng(8)
        np.savez(self.root / "tokens_and_side.npz", window_times_s=self.t, window_side_summary=rng.normal(size=(16, 40)))
        for tier in ("codevec", "prequant"):
            np.save(self.root / f"window_{tier}_mean.npy", rng.normal(size=(16, 64)))
        manifest = {"entry": "human/eeg", "files": [p.name for p in self.root.iterdir()]}
        (self.root / "manifest.json").write_text(json.dumps(manifest))

    def test_prepooled_decoders_use_the_complete_source_interval(self):
        times = windows(16, 1., 1.)
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["encoding_context"] = {"bounds": "window_source_times_s"}
        path.write_text(json.dumps(manifest))
        data = dict(window_times_s=times, window_side_summary=np.arange(32.).reshape(16, 2))
        np.savez(self.root / "tokens_and_side.npz", **data, window_source_times_s=times + [-.2, .2])
        np.savez(self.target, window_times_s=times, targets=self.y, fold=np.repeat([-1, 7], 8))
        for report in (analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=2),
                       run_multivariable_decoding(self.root, self.target, self.out, n_shifts=2)):
            fold = report["cross_validation"]["folds"][0]
            self.assertEqual((fold["train"], fold["test"], fold["shared_context_purged"]), (7, 8, 1))
        np.savez(self.root / "tokens_and_side.npz", **data)
        with self.assertRaisesRegex(ValueError, "window_source_times_s"):
            analyze_neural_probe(self.root, self.target, output_dir=self.out)

    def test_paired_target_filter_support_is_preserved_after_pooling(self):
        times = windows(16, 1., 1.)
        np.savez(self.root / "tokens_and_side.npz", window_times_s=times,
                 window_side_summary=np.arange(32.).reshape(16, 2))
        target = self.root / "paired"
        target.mkdir()
        (target / "manifest.json").write_text(json.dumps(
            dict(entry="human/eeg", encoding_context={"bounds": "window_source_times_s"})))
        for n in (16, 32):
            y = windows(n, 16 / n, 16 / n)
            np.savez(target / "tokens_and_side.npz", window_times_s=y, window_source_times_s=y + [-.2, .2])
            np.save(target / "window_prequant_mean.npy", np.arange(n, dtype=float)[:, None])
            report = analyze_neural_probe(self.root, target, output_dir=self.out, n_permutations=2)
            folds = report["cross_validation"]["folds"]
            self.assertEqual([f["shared_context_purged"] for f in folds], [1, 2, 2, 2, 1])

    def test_trial_order_does_not_produce_physical_lags(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "clock_source": "trial_order"}))
        ids = np.arange(len(self.y))
        np.savez(self.root / "tokens_and_side.npz", window_times_s=self.t, window_trial_id=ids,
                 window_side_summary=np.ones((len(ids), 40)))
        np.savez(self.target, targets=self.y, trial_id=ids)
        result = analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=2)
        self.assertEqual(result["temporal_lag_details"], [])
        self.assertIsNone(result["cross_validation"]["median_stride_s"])
        self.assertIn("trial order", result["cross_validation"]["shift_scope"])

    def test_row_order_alone_rejected(self):
        np.savez(self.target, targets=self.y[::-1])
        for tool in (analyze_neural_probe, run_multivariable_decoding):
            with self.assertRaisesRegex(ValueError, "trial_id or physical"):
                tool(self.root, self.target, output_dir=self.out)

    def test_scalar_and_column_probes(self):
        results = []
        for y in [self.y, self.y[:, None]]:
            np.savez(self.target, window_times_s=self.t, targets=y)
            result = analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=2)
            self.assertEqual(result["cross_validation"]["target_alignment"], "timestamps")
            self.assertIn("+0.50s (step +1)", result["temporal_lag_cka"])
            results.append(result["alignment_metrics"]["block_cv_ridge_alignment"])
        self.assertEqual(*results)

    def test_both_decoders_reject_shifted_targets(self):
        np.savez(self.target, targets=self.y, window_times_s=self.t + 0.25,
                 target_meta_json=json.dumps({"targets": {"kind": "regression"}}))
        with self.assertRaisesRegex(ValueError, "window_times_s mismatch"):
            analyze_neural_probe(self.root, self.target, output_dir=self.out)
        with self.assertRaisesRegex(ValueError, "window_times_s mismatch"):
            run_multivariable_decoding(self.root, self.target, self.out)

    def test_both_decoders_use_predefined_holdout_and_purge(self):
        labels = np.arange(16) % 2
        fold = np.repeat([-1, 7], 8)
        np.savez(self.target, labels=labels, fold=fold, window_times_s=self.t)
        x, _, _ = _load_neural_features(self.root, "prequant_and_side", for_cv=True)
        scaler = StandardScaler().fit(x[:5])
        classifier = LogisticRegression(max_iter=500, class_weight="balanced")
        classifier.fit(scaler.transform(x[:5]), labels[:5])
        expected = balanced_accuracy_score(labels[8:], classifier.predict(scaler.transform(x[8:])))
        probe = analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=2)
        multi = run_multivariable_decoding(self.root, self.target, self.out, n_shifts=2)
        for result in (probe, multi):
            cv = result["cross_validation"]
            self.assertEqual(cv["scheme"], "predefined")
            self.assertEqual(cv["n_test"], 8)
            self.assertEqual(cv["folds"], [{"fold_id": 7, "train": 5, "test": 8, "purged": 3}])
            self.assertIn("predefined fold", cv["shift_scope"])
        self.assertEqual(probe["balanced_accuracy"], expected)
        self.assertEqual(multi["targets"]["labels"]["primary_score"], expected)

    def test_both_decoders_reject_conflicting_fold_and_groups(self):
        np.savez(self.target, window_times_s=self.t, targets=self.y, fold=np.repeat([-1, 2], 8), groups=np.arange(16) // 4)
        with self.assertRaisesRegex(ValueError, "either groups or"):
            analyze_neural_probe(self.root, self.target, output_dir=self.out)
        with self.assertRaisesRegex(ValueError, "either groups or"):
            run_multivariable_decoding(self.root, self.target, self.out)

    def test_regression_scores_only_held_out_rows_without_fmri_side_info(self):
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text())
        path.write_text(json.dumps(dict(manifest, entry="human/fmri_dynamic")))
        # The training and test slopes have opposite signs.
        x = np.arange(16, dtype=float)[:, None]
        np.save(self.root / "window_prequant_mean.npy", x)
        np.savez(self.target, window_times_s=self.t, targets=np.r_[0:8, 8:0:-1], fold=np.repeat([-1, 7], 8))
        probe = analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=1)
        multi = run_multivariable_decoding(self.root, self.target, self.out, n_shifts=1)
        self.assertEqual(probe["feature_tier"], "prequant")
        self.assertEqual(multi["primary_tier"], "prequant")
        self.assertEqual(probe["alignment_metrics"]["block_cv_ridge_alignment"], -1.0)
        self.assertEqual(multi["targets"]["targets"]["primary_score"], -1.0)
        self.assertFalse(any("side" in k for k in multi["feature_tiers"]))
        self.assertFalse(any("side" in k for k in probe["representation_tier_comparison_cka"]))

    def test_side_masks_omit_invalid_columns_and_fit_only_training_observations(self):
        manifest = {"entry": "human/eeg", "n_windows": 16, "n_rows": 2}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        values = np.random.default_rng(2).normal(size=(16, 4))
        valid = np.ones((16, 1, 2), dtype=bool)
        valid[:8, :, 1] = False
        np.savez(self.root / "tokens_and_side.npz", window_times_s=self.t, window_side_summary=values,
                 window_row_valid=valid)
        x, _, _ = _load_neural_features(self.root, "side_only", for_cv=True)
        self.assertTrue(np.isnan(x[:8, 1::2]).all())
        cv = make_window_cv(self.t, fold=np.repeat([-1, 9], 8))
        np.testing.assert_allclose(_cv_predict(x, self.y, cv)[8:],
                                   _cv_predict(x[:, ::2], self.y, cv)[8:])

    def test_explicit_task_and_constant_targets(self):
        np.savez(self.target, window_times_s=self.t, targets=np.ones(16), target_meta_json=json.dumps({"targets": {"kind": "regression"}}))
        for task, message in [("unknown", "task_type"), ("classification", "labels"), ("auto", "varying")]:
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, message):
                analyze_neural_probe(self.root, self.target, task_type=task, output_dir=self.out)
        with self.assertRaisesRegex(ValueError, "varying"):
            run_multivariable_decoding(self.root, self.target, self.out)

    def test_duplicate_factor_names_do_not_overwrite(self):
        meta = {"a": {"label": "speed"}, "b": {"label": "speed"}}
        np.savez(self.target, window_times_s=self.t, a=self.y, b=self.y**2, target_meta_json=json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "distinct target labels"):
            run_multivariable_decoding(self.root, self.target, self.out)

    def test_final_states_keep_separate_features_and_shared_windows(self):
        rng = np.random.default_rng(2)
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text())
        for model in ("encoder", "decoder"):
            tier = model + "_features"
            data = rng.normal(size=(16, 1024)).astype(np.float32)
            name = f"window_{model}_mean.npy"
            np.save(self.root / name, data)
            with self.assertRaisesRegex(FileNotFoundError, "not declared"):
                _load_neural_features(self.root, tier)
            manifest["files"].append(name)
            path.write_text(json.dumps(manifest))
            values, times, _ = _load_neural_features(self.root, tier)
            np.testing.assert_array_equal(values, data)
            np.testing.assert_array_equal(times, self.t)
        np.savez(self.target, window_times_s=self.t, y=self.y, target_meta_json=json.dumps({"y": {"kind": "regression"}}))
        report = run_multivariable_decoding(self.root, self.target, self.out, n_shifts=2)
        self.assertEqual(report["primary_tier"], "decoder_and_side")
        self.assertEqual(set(report["feature_tiers"]), {
            "encoder_features", "prequant", "codevec", "decoder_features", "prequant_and_side", "decoder_and_side",
        })
        self.assertEqual(set(report["targets"]["y"]["feature_ladder"]), set(report["feature_tiers"].values()))

    def test_duplicate_factors_and_stray_decoder(self):
        np.save(self.root / "window_decoder_mean.npy", self.y[:, None])
        np.savez(self.target, a=self.y, b=self.y, window_times_s=self.t,
                 target_meta_json=json.dumps({"a": {"kind": "regression"}, "b": {"kind": "regression"}}))
        result = run_multivariable_decoding(self.root, self.target, self.out, n_shifts=2)
        self.assertEqual(result["primary_tier"], "prequant_and_side")
        self.assertEqual(result["primary_representation"], "brainµ Prequant + Window mean + log scale")
        self.assertEqual(result["descriptive_similarity"]["residual_cka"], {"a": None, "b": None})
        self.assertEqual(result["cross_validation"]["target_alignment"], "timestamps")
        self.assertEqual(result["cross_validation"]["n_shifts"], 2)

    def test_missing_training_class_is_reported(self):
        np.savez(self.target, window_times_s=self.t, labels=np.repeat([0, 1], 8), groups=np.repeat([0, 1], 8))
        result = analyze_neural_probe(self.root, self.target, output_dir=self.out, n_permutations=2)
        self.assertEqual(result["cross_validation"]["folds_missing_training_classes"], [1, 2])
        self.assertEqual(result["cross_validation"]["n_shifts"], 2)
