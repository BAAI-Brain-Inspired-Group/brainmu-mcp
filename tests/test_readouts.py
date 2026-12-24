"""Fixed-grid readouts must keep trial, patch and codebook identity."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from brainmu_mcp.analysis.readouts import (
    LAYOUTS,
    compare_neural_representations,
    grid_shape,
    id_gram,
    linear_gram,
    readout,
)
from brainmu_mcp.analysis.window_cv import make_window_cv
from brainmu_mcp.representations.alignment import align_to_neural_windows


class TestReadout(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.targets = root / "targets.npz"
        n = 20
        y = np.arange(n) % 2
        offsets = np.arange(n + 1) * 4
        self.ids = np.arange(n) + 100
        self.grid = dict(window_times_s=np.column_stack([np.arange(n), np.arange(n) + 1]),
                         window_token_offsets=offsets, window_trial_id=self.ids.astype(str),
                         block_token_offsets=np.column_stack([offsets[:-1], offsets[1:]]),
                         coordinates_flat=np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (n, 1)),
                         ids_flat=(y[:, None] ^ [0, 0, 1, 1]).reshape(-1, 1))
        np.savez(root / "tokens_and_side.npz", **self.grid)
        np.save(root / "codevec_flat.npy", self.grid["ids_flat"].astype(np.float32))
        (root / "manifest.json").write_text(json.dumps(dict(
            n_windows=n, total_tokens=n * 4, clock_source="trial_order", representations_saved=["ids", "codevec"]
        )))
        np.savez(self.targets, labels=y, trial_id=self.ids, fold=np.arange(n) // 4)

    def run_tool(self, **kwargs):
        return compare_neural_representations(self.root, self.targets, "classification", **kwargs)

    def test_subset_matches_both_endpoints_uniquely_within_one_microsecond(self):
        from brainmu_mcp.analysis.observations import aligned_rows

        table = dict(window_times_s=np.array([[2., 3.], [1., 2.], [3., 4.]]), labels=np.array([2, 1, 3]))
        bundle = dict(window_times_s=np.array([[1., 2.], [2., 3.]]) + 9e-7)
        meta = dict(selection=True, clock_source="timestamps")
        rows = aligned_rows(table, bundle, meta, ["labels"])
        np.testing.assert_array_equal(rows["labels"], [1, 2])
        for interval in ([1., 2.000001], [2., 3.000001]):
            table["window_times_s"][2] = interval
            with self.assertRaisesRegex(ValueError, "exactly once"):
                aligned_rows(table, bundle, meta, ["labels"])
        table["window_times_s"][2] = [3., 4.]
        bundle["window_times_s"][0, 1] += 2e-7
        with self.assertRaisesRegex(ValueError, "exactly once"):
            aligned_rows(table, bundle, meta, ["labels"])

    def test_retained_axis_and_tie_reporting(self):
        path = self.root / "heldout.npz"
        report = self.run_tool(layouts=list(LAYOUTS), output_npz_path=path)
        self.assertEqual(report["grid_shape"], [20, 2, 2])
        self.assertEqual(report["test_counts"], [10, 10])
        self.assertEqual(len(report["scores"]), 8)
        for row in report["scores"]:
            retained = row["layout"] in ("grid", "space")
            self.assertEqual(row["balanced_accuracy"], 1.0 if retained else 0.5)
            self.assertEqual(row["ties"], 0 if retained else 20)
            self.assertEqual(row["recall_by_class"], [1., 1.] if retained else [.5, .5])
            self.assertEqual(row["auc_folds"], 5)
            self.assertEqual("warning" in row, not retained)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["fold"], np.arange(20) // 4)
            np.testing.assert_array_equal(z["codevec_grid"].argmax(1), z["labels"])
        with self.assertRaises(FileExistsError):
            self.run_tool(output_npz_path=path)

    def test_mean_layout_allows_different_window_sizes(self):
        original = self.run_tool(layouts=["mean", "space"])
        pooled = self.run_tool(layouts=["mean"])
        self.assertEqual(pooled["scores"], [r for r in original["scores"] if r["layout"] == "mean"])
        offsets = np.r_[0, np.cumsum(np.tile([3, 5], 10))]
        self.grid.update(window_token_offsets=offsets,
                         block_token_offsets=np.column_stack([offsets[:-1], offsets[1:]]))
        np.savez(self.root / "tokens_and_side.npz", **self.grid)
        with self.assertRaisesRegex(ValueError, "same nonempty blocks"):
            self.run_tool(layouts=["space"])
        result = self.run_tool(layouts=["mean"])
        default = self.run_tool()
        self.assertEqual(default["scores"], result["scores"])
        self.assertIn("mean", default["layout_notice"])
        saved = self.run_tool(export_features=True, output_npz_path=self.root / "varied.npz")
        self.assertEqual(saved["scores"], result["scores"])
        self.assertEqual(result["tokens_per_window"], {"min": 3, "max": 5})
        for row in result["scores"]:
            self.assertEqual(row["balanced_accuracy"], 1.)
        offsets[1] = 0
        np.savez(self.root / "tokens_and_side.npz", **self.grid)
        with self.assertRaisesRegex(ValueError, "token ranges"):
            self.run_tool(layouts=["mean"])

    def test_regression_reference_uses_actual_training_means(self):
        label = np.arange(20, dtype=float)
        np.savez(self.targets, targets=label, trial_id=self.ids)
        np.save(self.root / "codevec_flat.npy", np.ones((80, 1)))
        args = dict(bundle_dir=self.root, targets_npz_path=self.targets, task_type="regression",
                    representations=["codevec"], layouts=["mean"])
        res = compare_neural_representations(**args)
        self.assertEqual(res["metric"], "r2_vs_train_mean")
        row = res["scores"][0]
        self.assertLess(row["pearson_r"], -.97)
        self.assertAlmostEqual(row["r2_vs_train_mean"], 0.)
        with self.assertRaisesRegex(ValueError, "physical"):
            compare_neural_representations(**args, gap_s=1)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), clock_source="sampling_rate")))
        np.save(self.root / "codevec_flat.npy", np.repeat(label, 4)[:, None])
        path = self.root / "readout.npz"
        res = compare_neural_representations(**args, gap_s=1, output_npz_path=path)
        with np.load(path) as z:
            means = np.empty(len(label))
            for i in range(5):
                tr, te = z[f"train_rows_{i}"], z[f"test_rows_{i}"]
                self.assertGreater(np.min(np.abs(tr[:, None] - te)), 1)
                means[te] = label[tr].mean()
            r2 = 1 - np.square(z["codevec_mean"] - label).sum() / np.square(label - means).sum()
        self.assertAlmostEqual(res["scores"][0]["r2_vs_train_mean"], r2)

    def test_default_skips_duplicate_single_axis_layouts(self):
        self.assertEqual(len(self.run_tool()["scores"]), 8)
        self.grid["coordinates_flat"] = np.tile([[0, 0], [0, 1], [0, 2], [0, 3]], (20, 1))
        np.savez(self.root / "tokens_and_side.npz", **self.grid)
        report = self.run_tool(representations=["ids"])
        self.assertEqual([r["layout"] for r in report["scores"]], ["mean", "grid"])
        explicit = self.run_tool(representations=["ids"], layouts=["space", "time"])
        self.assertEqual([r["layout"] for r in explicit["scores"]], ["space", "time"])

    def test_sparse_counts_match_explicit_one_hot(self):
        ids = np.random.default_rng(42).integers(0, 4, (12, 3, 5, 8))
        one_hot = np.eye(4)[ids]
        for axes in LAYOUTS.values():
            expected = linear_gram(one_hot.mean(axis=axes))
            np.testing.assert_allclose(id_gram(ids, axes), expected, atol=1e-12)
            np.testing.assert_allclose(id_gram(4095 - ids, axes), expected, atol=1e-12)

    def test_combination_matches_explicit_features_fitted_on_training_rows(self):
        rng = np.random.default_rng(31)
        counts = rng.integers(0, 3, (20, 4))
        ids = np.eye(3)[counts].mean(axis=1)
        vectors = rng.normal(size=(20, 4, 5))
        side = rng.normal(size=(20, 4)) * [1e-10, 1e3, 1e-6, 1.]
        side[:, 2:] = np.abs(side[:, 2:])
        y = rng.normal(size=20)
        fold = np.arange(20) // 4
        manifest = dict(n_windows=20, n_rows=2, row_labels=["a", "b"], entry="human/eeg")
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        np.savez(self.root / "tokens_and_side.npz", **dict(self.grid, ids_flat=counts.reshape(-1, 1)),
                 window_side_summary=side)
        np.save(self.root / "codevec_flat.npy", vectors.reshape(-1, 5))
        np.savez(self.targets, targets=y, trial_id=self.ids, fold=fold)
        output = self.root / "results.npz"
        report = compare_neural_representations(
            self.root, self.targets, "regression", layouts=["mean", "space"], output_npz_path=output,
            representations=["side_info", "ids+side_info", "ids+codevec+side_info"])
        self.assertEqual(len(report["scores"]), 5)
        with np.load(output) as z:
            for i in range(5):
                train, test = fold != i, fold == i
                stats = (side - side[train].mean(0)) / side[train].std(0)
                for key, parts in [("side_info_window", [stats]), ("ids+side_info_mean", [ids, stats]),
                                   ("ids+codevec+side_info_mean", [ids, vectors.mean(1), stats])]:
                    design = np.column_stack([p / np.sqrt(p[train].var(0).sum() * len(parts)) for p in parts])
                    pred = Ridge().fit(design[train], y[train]).predict(design[test])
                    np.testing.assert_allclose(z[key][test], pred, atol=1e-12)

    def test_invalid_rows_and_constant_columns_do_not_add_information(self):
        rng = np.random.default_rng(91)
        y = np.arange(20) % 2
        stats = rng.normal(size=(20, 6))
        stats[:, 3:] = np.abs(stats[:, 3:])
        mask = np.ones((20, 1, 3), bool)
        mask[::3, 0, 1] = False
        mask[:, :, 2] = False
        a = readout((), y, [(np.arange(12), np.arange(12, 20))], True, side=np.ones((20, 4)))[1]
        np.testing.assert_allclose(a[12:], .5)
        manifest = dict(n_windows=20, n_rows=3, entry="human/eeg")
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        for i in range(2):
            stats[~np.tile(mask[:, 0], (1, 2))] = i * 1e8
            np.savez(self.root / "tokens_and_side.npz", **self.grid, window_side_summary=stats, window_row_valid=mask)
            self.run_tool(representations=["ids+side_info"], layouts=["mean"], output_npz_path=self.root / f"{i}.npz")
        with np.load(self.root / "0.npz") as first, np.load(self.root / "1.npz") as second:
            np.testing.assert_array_equal(first["ids+side_info_mean"], second["ids+side_info_mean"])

    def test_require_explicit_valid_components(self):
        for bad in [["ids+"], ["ids+ids"], ["unknown+codevec"], ["ids+codevec", "codevec+ids"]]:
            with self.assertRaisesRegex(ValueError, "representations"):
                self.run_tool(representations=bad)
        with self.assertRaisesRegex(ValueError, "window_side_summary"):
            self.run_tool(representations=["ids+side_info"])
        with self.assertRaisesRegex(ValueError, "both"):
            self.run_tool(representations=["side_info+window_mean"])

    def test_individual_statistics_and_legacy_codevec_inventory(self):
        manifest = dict(n_windows=20, n_rows=1, representations_saved=["ids", "side_info"],
                        files=["tokens_and_side.npz", "codevec_flat.npy"])
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        stats = np.column_stack([self.ids % 2, np.ones(20)])
        np.savez(self.root / "tokens_and_side.npz", **self.grid, window_side_summary=stats)
        default = self.run_tool(layouts=["mean"])
        self.assertEqual([r["representation"] for r in default["scores"]], ["ids", "codevec"])
        result = self.run_tool(representations=["window_mean", "window_log_scale", "ids+window_mean"],
                               layouts=["mean"])
        self.assertEqual([r["balanced_accuracy"] for r in result["scores"]], [1., .5, 1.])

    def test_predefined_folds_and_purging(self):
        times = np.column_stack([np.arange(10), np.arange(10) + 2])
        fold = np.array([-1] * 6 + [3] * 4)
        cv = make_window_cv(times, fold=fold)
        train, test = cv.splits[0]
        np.testing.assert_array_equal(train, np.arange(5))
        np.testing.assert_array_equal(test, np.arange(6, 10))
        self.assertEqual(cv.summary["folds"][0]["purged"], 1)
        with self.assertRaisesRegex(ValueError, "groups"):
            make_window_cv(times, groups=fold, fold=fold)
        for bad in [fold.astype(float), fold[:-1], -np.ones(10, int), fold - 1]:
            with self.assertRaises(ValueError):
                make_window_cv(times, fold=bad)

    def test_alignment_and_invalid_grids(self):
        for trial in (self.ids[::-1], None):
            data = {} if trial is None else {"trial_id": trial}
            np.savez(self.targets, labels=self.ids % 2, window_times_s=self.grid["window_times_s"], **data)
            with self.assertRaisesRegex(ValueError, "trial_id"):
                self.run_tool()
        bad = dict(self.grid, coordinates_flat=self.grid["coordinates_flat"].copy())
        bad["coordinates_flat"][4] = [1, 1]
        with self.assertRaisesRegex(ValueError, "positions"):
            grid_shape(bad)
        bad["coordinates_flat"][::4] = [0, 1]
        with self.assertRaisesRegex(ValueError, "ordered"):
            grid_shape(bad)
        bad = dict(self.grid, block_token_offsets=self.grid["window_token_offsets"][:-1, None] + [0, 2, 4])
        bad["coordinates_flat"] = np.tile([[0, 0], [0, 1]], (40, 1))
        self.assertEqual(grid_shape(bad), (20, 2, 2))

    def test_weighted_multiclass_matches_primal_ridge(self):
        x = np.random.default_rng(7).normal(size=(20, 8))
        y = np.arange(20) % 3
        tr, te = np.arange(13), np.arange(13, 20)
        _, pred = readout(linear_gram(x), y, [(tr, te)], True)
        weights = len(tr) / (3 * np.bincount(y[tr])[y[tr]])
        mean = np.average(x[tr], axis=0, weights=weights)
        scale = np.average(((x[tr] - mean) ** 2).sum(axis=1), weights=weights)
        model = Ridge(alpha=scale).fit(x[tr], np.eye(3)[y[tr]], sample_weight=weights)
        np.testing.assert_allclose(pred[te], model.predict(x[te]), atol=1e-12)
        self.assertTrue(np.isnan(pred[tr]).all())
        with self.assertRaisesRegex(ValueError, "training fold"):
            readout(linear_gram(x), y, [(tr[y[tr] != 1], te)], True)

    def test_regression_groups(self):
        np.savez(self.targets, trial_id=self.ids, targets=self.ids % 2, groups=np.arange(20) // 4)
        result = compare_neural_representations(self.root, self.targets, "regression")
        self.assertEqual(result["cv"]["scheme"], "group")
        for row in result["scores"]:
            if row["layout"] in ("grid", "space"):
                self.assertAlmostEqual(row["pearson_r"], 1)
                self.assertEqual(row["r_folds"], 5)
            else:
                self.assertIsNone(row["pearson_r"])

    def test_aligned_scalar_stream_is_a_regression_target(self):
        (self.root / "manifest.json").write_text(json.dumps(dict(n_windows=20, clock_source="timestamps_s")))
        samples, aligned = self.root / "samples.npz", self.root / "aligned.npz"
        np.savez(samples, timestamps_s=np.arange(40) / 2, values=np.repeat(self.ids % 2, 2))
        align_to_neural_windows(self.root, samples, aligned)
        result = compare_neural_representations(self.root, aligned, "regression", layouts=["space"])
        self.assertAlmostEqual(result["scores"][0]["pearson_r"], 1)
        np.savez(samples, timestamps_s=np.arange(40) / 2, values=np.ones((40, 2)))
        path = self.root / "multi.npz"
        align_to_neural_windows(self.root, samples, path)
        with self.assertRaisesRegex(ValueError, "target vector"):
            compare_neural_representations(self.root, path, "regression")
