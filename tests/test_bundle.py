"""CPU-only bundle integrity checks, independent of tokenizer weights."""
import json
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from brainmu_mcp._braintoken import preprocess as pp
from brainmu_mcp._braintoken.registry import registry
from brainmu_mcp.analysis.trajectories import analyze_latent_trajectories
from brainmu_mcp.array_io import BundleWriter, open_npz
from brainmu_mcp.braintoken.encoder import (
    _band_error_ratio,
    _batches,
    _encode_with_hidden,
    _signal_sha256,
    decode_and_qc_bundle,
    encode_neural_to_bundle,
    summarize_neural_bundle,
)
from brainmu_mcp.braintoken.validator import validate_prepared_npz
from brainmu_mcp.braintoken.windows import WindowPlan, plan_windows
from brainmu_mcp.representations.bundle import bundle_file, check_tokenizer, has_decoder, inspect_bundle, read_manifest


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / "bundle"

    def test_encoder_states_follow_tokens_and_hook_does_not_survive_failure(self):
        projection = torch.nn.Identity()
        model = SimpleNamespace(quant_proj=projection)
        windows = [torch.ones(2, 1024), torch.zeros(1, 1024)]

        def encode(items):
            if items[-1] is None:
                projection(items[0])
                raise TypeError("invalid window")
            return [SimpleNamespace(n_tokens=len(projection(x))) for x in items]

        tok = SimpleNamespace(model=model, encode=encode)
        _, hidden = _encode_with_hidden(tok, windows)
        torch.testing.assert_close(hidden, windows)
        with self.assertRaises(TypeError):
            _encode_with_hidden(tok, [*windows, None])
        self.assertFalse(projection._forward_pre_hooks)

    def _inspection_bundle(self, *, archive=False, manifest=None, **arrays):
        self.bundle.mkdir(exist_ok=True)
        meta = dict(entry="human/eeg", n_windows=3, total_tokens=6, clock_source="sampling_rate",
                    bundle_type="brainrosetta_tokens_v1" if archive else "brainmu_neural_bundle_v1")
        data = dict(window_times_s=np.array([[8, 9], [0, 6], [1, 3]], np.uint32), window_token_offsets=[0, 1, 6, 6],
                    ids_flat=np.zeros((6, 8), int), coordinates_flat=np.zeros((6, 2), int))
        if archive:
            data["codebook_normalized"] = np.zeros((8, 4, 2))
        else:
            np.save(self.bundle / "codevec_flat.npy", np.ones((6, 2)))
        (self.bundle / "manifest.json").write_text(json.dumps(meta | (manifest or {})))
        np.savez_compressed(self.bundle / "tokens_and_side.npz", **(data | arrays))

    def test_description_lists_exact_sensor_names_for_selection(self):
        from brainmu_mcp.representations.spatial import _match

        names = np.array(["EEG-C3", "EEG-C4"])
        self._inspection_bundle(channel_names=names, channel_regions=["central", "central"])
        desc = inspect_bundle(self.bundle, describe=True)["description"]
        self.assertEqual(desc["channel_names"], names.tolist())
        self.assertEqual(desc["region_labels"], ["central"])
        with self.assertRaisesRegex(ValueError, "EEG-C3"):
            _match(names, ["C3"], "channels")
        self._inspection_bundle(channel_names=[f"sensor-{i}" for i in range(150)])
        desc = inspect_bundle(self.bundle, describe=True)["description"]
        self.assertTrue(desc["channel_names_truncated"])
        self.assertEqual((desc["n_channels"], len(desc["channel_names"])), (150, 128))

    def test_description_excludes_unassigned_slots_and_nested_time(self):
        valid = np.array([[[1, 0], [0, 0]], [[1, 0], [0, 1]], [[0, 0], [0, 0]]], bool)
        self._inspection_bundle(manifest=dict(n_rows=2, n_channels=2), window_row_valid=valid,
                                side_units=[["V", "absent"], ["absent", "V"]],
                                channel_rows=[0, 1], channel_slots=[0, 1], window_side_summary=np.zeros((3, 8)),
                                obs_masks=np.zeros((3, 2, 2, 4, 32), bool))
        baseline = inspect_bundle(self.bundle)
        self.assertNotIn("description", baseline)
        before = {p: p.stat().st_mtime_ns for p in self.bundle.iterdir()}
        getitem = np.lib.npyio.NpzFile.__getitem__

        def metadata_only(source, key):
            self.assertIn(key, {"window_times_s", "window_token_offsets", "side_units", "channel_rows", "channel_slots"})
            return getitem(source, key)

        with patch.object(np.lib.npyio.NpzFile, "__getitem__", metadata_only):
            report = inspect_bundle(self.bundle, describe=True)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.bundle.iterdir()})
        desc = report.pop("description")
        self.assertEqual(report, baseline)
        self.assertEqual(desc["tokens_per_window"], dict(min=0, median=1., max=5))
        self.assertEqual(desc["empty_windows"], 1)
        self.assertEqual(desc["window_duration_s"], dict(min=1., median=2., max=6.))
        self.assertEqual((desc["window_union_s"], desc["window_gap_s"]), (7., 2.))
        self.assertEqual(desc["normalization_validity"],
                         dict(source="window_row_valid", channels=2, valid=3, missing=3))

    def test_archive_counts_stored_segments_once_on_relative_clocks(self):
        self._inspection_bundle(archive=True, manifest=dict(n_segments=2, clock_source="trial_order"),
                                segment_indices_flat=[1, 0, 0, 0, 0, 1], segment_times_s=[[0., 8.], [8., 10.]],
                                segment_channel_valid=[[True, False], [True, True]])
        desc = inspect_bundle(self.bundle, describe=True)["description"]
        self.assertNotIn("window_union_s", desc)
        self.assertNotIn("window_gap_s", desc)
        self.assertEqual(desc["stored_segment_duration_s"], dict(min=2., median=5., max=8.))
        self.assertEqual(desc["normalization_validity"],
                         dict(source="segment_channel_valid", channels=2, valid=3, missing=1))

    def test_description_without_mask_or_segment_statistics(self):
        self._inspection_bundle(archive=True)
        desc = inspect_bundle(self.bundle, describe=True)["description"]
        self.assertIsNone(desc["normalization_validity"])
        self.assertNotIn("stored_segment_duration_s", desc)
        self._inspection_bundle(window_row_valid=np.zeros((3, 2, 2), bool))
        self.assertIsNone(inspect_bundle(self.bundle, describe=True)["description"]["normalization_validity"])
        self._inspection_bundle(manifest=dict(entry="human/fmri_dynamic", run_shape=[10, 4, 4, 4],
                                              tr_s=2., brain_mask_voxels=47))
        desc = inspect_bundle(self.bundle, describe=True)["description"]
        self.assertIsNone(desc["normalization_validity"])
        self.assertEqual((desc["run_duration_s"], desc["brain_mask_voxels"]), (20., 47))

    def test_validity_spans_read_chunks_in_both_storage_orders(self):
        n = 60001
        slots, rows = np.array([0, 1]), np.array([2, 0])
        for order in ("C", "F"):
            flags = np.zeros((n, 2, 9), bool, order=order)
            flags[1:, slots, rows] = True
            times = np.arange(n)[:, None] + [0., 1.]
            self._inspection_bundle(manifest=dict(n_windows=n), window_row_valid=flags, window_times_s=times,
                                    window_token_offsets=np.minimum(np.arange(n + 1), 6),
                                    channel_slots=slots, channel_rows=rows)
            validity = inspect_bundle(self.bundle, describe=True)["description"]["normalization_validity"]
            self.assertEqual(validity, dict(source="window_row_valid", channels=2, valid=2 * (n - 1), missing=2))

    def test_description_rejects_inconsistent_metadata(self):
        for bad, error in [
            (dict(window_token_offsets=np.array([0, 3, 2, 6], np.uint64)), "window_token_offsets"),
            (dict(block_token_offsets=[[0, 1], [1, 4], [4, 6]]), "disagree"),
            (dict(ids_flat=np.zeros((5, 8), int)), "ids_flat"),
            (dict(window_row_valid=np.ones((3, 1, 2), int)), "window_row_valid"),
            (dict(window_row_valid=np.ones((3, 1, 2), bool), side_units=[["V", "absent"]]), "unassigned"),
            (dict(archive=True, manifest=dict(n_segments=1), segment_times_s=[[1., 1.]]), "segment_times_s"),
        ]:
            with self.subTest(error=error):
                self._inspection_bundle(**bad)
                with self.assertRaisesRegex(ValueError, error):
                    inspect_bundle(self.bundle, describe=True)

    def test_auto_ignores_unlisted_features(self):
        t = np.arange(12) * 0.5
        rng = np.random.default_rng(1)
        tokens = {"window_times_s": np.column_stack([t, t + 2]), "window_side_summary": rng.normal(size=(12, 4))}
        arrays = {"window_prequant_mean.npy": rng.normal(size=(12, 64))}
        manifest = {"entry": "human/eeg", "representations_saved": ["ids"]}
        with BundleWriter.create(self.bundle) as writer:
            for name, array in arrays.items():
                writer.append(name, array)
            writer.finish(tokens, manifest, time.time())
        self.assertEqual(set(read_manifest(self.bundle)["files"]), {p.name for p in self.bundle.iterdir()})
        decoder = "window_decoder_mean.npy"
        np.save(self.bundle / decoder, rng.normal(size=(12, 1024)))
        with patch("brainmu_mcp.analysis.trajectories._render_trajectory_figure"):
            report = analyze_latent_trajectories(self.bundle, self.root / "out")
        self.assertEqual(report["representation_used"], "prequant_and_side")
        with self.assertRaisesRegex(FileNotFoundError, "not declared"):
            bundle_file(self.bundle, read_manifest(self.bundle), decoder)
        targets = self.root / "shifted.npz"
        np.savez(targets, window_times_s=tokens["window_times_s"] + 0.5, modality_names=["EMG"], stream_0=t)
        with self.assertRaisesRegex(ValueError, "window_times_s"):
            analyze_latent_trajectories(self.bundle, self.root / "out", modalities_npz_path=targets)

    def test_optional_tier_requires_consistent_metadata(self):
        name = "window_decoder_mean.npy"
        files = {"files": [name]}
        reps = {"representations_saved": ["decoder_features"]}
        with self.assertRaisesRegex(FileNotFoundError, "Incomplete"):
            has_decoder(self.root, files | reps)
        (self.root / name).touch()
        for manifest in (files, reps, files | reps):
            self.assertTrue(has_decoder(self.root, manifest))
        for manifest in ({}, files | {"representations_saved": ["ids"]}, reps | {"files": []}):
            self.assertFalse(has_decoder(self.root, manifest))

    def test_failed_write_preserves_other_files(self):
        self.bundle.mkdir()
        existing = self.bundle / "codevec_flat.npy"
        existing.write_bytes(b"previous run")
        with self.assertRaises(FileExistsError), BundleWriter.create(self.bundle) as writer:
            writer.append("ids_flat", np.zeros((16, 8), dtype=np.int64))
            writer.append("prequant_flat.npy", np.ones((16, 64)))
            writer.append_masks(np.ones((1, 1, 2, 8), dtype=bool), 2)
            writer.append(existing.name, np.zeros(1))
        self.assertEqual(list(self.bundle.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"previous run")

    def test_incremental_arrays_and_compressed_mmap(self):
        x = np.arange(161 * 64, dtype=np.float32).reshape(161, 64)
        with patch("brainmu_mcp.array_io._BUFFER", 512), BundleWriter.create(self.bundle) as writer:
            for start in range(0, len(x), 16):
                writer.append("tokens", x[start:start + 16, ::2])
                writer.append("flat.npy", x[start:start + 16])
            self.assertFalse((self.bundle / "manifest.json").exists())
            writer.finish({"grid": np.array([64])}, {}, time.time())
        np.testing.assert_array_equal(np.load(self.bundle / "flat.npy"), x)
        with patch("brainmu_mcp.array_io._MAP_THRESHOLD", 512), open_npz(self.bundle / "tokens_and_side.npz") as z:
            self.assertIsInstance(z["tokens"], np.memmap)
            self.assertIs(z["tokens"], z["tokens"])
            np.testing.assert_array_equal(z["tokens"], x[:, ::2])
            np.testing.assert_array_equal(z["grid"], [64])
            scratch = z.scratch
        self.assertFalse(scratch.exists())

    def test_validation_before_loading_weights(self):
        signal = self.root / "signal.npz"
        np.savez(signal, data=np.ones((1, 512), dtype=np.float32) * 1e-5, fs=256.0, unit="V")
        with patch("brainmu_mcp.braintoken.encoder.get_runtime", side_effect=AssertionError("unexpected model access")):
            for field in ("window_s", "stride_s", "rate_hz"):
                for value in (0.0, -1.0, np.inf, np.nan, 1e-5):
                    with self.subTest(field=field, value=value):
                        result = encode_neural_to_bundle(signal, "mouse/eeg", self.bundle, **{field: value})
                        self.assertEqual(result["status"], "error")
                        self.assertIn(field, result["errors"][0])
            invalid = encode_neural_to_bundle(signal, "mouse/eeg", self.bundle, representations=["encodr"])
            self.assertIn("encodr", invalid["errors"][0])
            missing = encode_neural_to_bundle(self.root / "absent.npz", "mouse/eeg", self.bundle)
            self.assertIn("File not found", missing["errors"][0])
            self.assertFalse(self.bundle.exists())
            result = encode_neural_to_bundle(signal, "mouse/eeg", self.root)
            self.assertIn("output_dir", result["errors"][0])

    def test_tokenizer_identity(self):
        check_tokenizer({}, "current")
        check_tokenizer({"asset_sha256": "current"}, "current")
        with self.assertRaisesRegex(ValueError, "asset_sha256"):
            check_tokenizer({"asset_sha256": "previous"}, "current")

    def test_reference_identity_covers_all_groups_not_container_order(self):
        data = np.arange(2 * 150000, dtype=np.float64).reshape(2, -1)
        z = dict(groups=np.array(["dff", "event"]), data_dff=data, data_event=data, fs=np.array(10.))
        digest = _signal_sha256(z)
        self.assertEqual(digest, _signal_sha256(dict(reversed(list(z.items()))) | {
            "data_event": np.asfortranarray(data), "labels": np.array([1, 2])}))
        for change in ({"data_dff": data[::-1]}, {"data_event": data.reshape(1, -1)},
                       {"fs": np.array(11.)}, {"channel_names_dff": np.array(["A", "B"])}):
            self.assertNotEqual(digest, _signal_sha256(z | change))

    @staticmethod
    def _mock_runtime(entry, decode):
        # Exercise actual windowing and physical normalization, substituting only the model.
        token = SimpleNamespace(ids=torch.zeros(1, 8, dtype=torch.long), grid=(1, 1),
                                token_mask=torch.ones(1, dtype=torch.bool), coordinates=torch.zeros(1, 2, dtype=torch.long),
                                prequant=torch.ones(1, 64))
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: entry.max_tokens,
                              sha256="test", step=1, species=entry.key.split("/")[0], weight_state="ema", device="cpu",
                              encode=lambda blocks, **kwargs: [token] * len(blocks),
                              codebook_vectors=lambda ids: torch.ones(len(ids), 64),
                              from_ids=lambda key, ids, mask, **kwargs: token, decode=decode)
        return SimpleNamespace(lock=nullcontext(), get_tokenizer=lambda *a, **kw: tok)

    @patch("brainmu_mcp.braintoken.encoder._render_qc_figure")
    def test_presliced_clock_and_reference_qc(self, _plot):
        entry = registry()["mouse/eeg"]
        rt = self._mock_runtime(entry, lambda blocks, masks: [np.arange(m.size).reshape(m.shape) / m.size for m in masks])
        path = self.root / "input.npz"
        x = np.random.default_rng(91).normal(0, 1e-5, (2, 2, 256)).astype("float32")
        x[0, 1, 13] = np.nan
        metadata = dict(fs=256., channel_names=["C3", "C4"])
        np.savez(path, data=x, **metadata)
        result = encode_neural_to_bundle(path, entry.key, self.bundle, runtime=rt)
        self.assertEqual(result["manifest"]["clock_source"], "trial_order")
        self.assertIn("trial_id", str(result["warnings"]))
        np.savez_compressed(path, **metadata, data=np.asfortranarray(x))
        qc = decode_and_qc_bundle(self.bundle, save_reconstructed_physical=True, runtime=rt)
        self.assertEqual(qc["qc_metrics"]["reference_identity"], "verified")
        with np.load(qc["reconstructed_physical_npz"]) as z:
            self.assertEqual(z["fs"], 256.)
            np.testing.assert_array_equal(z["channel_names"], metadata["channel_names"])
            np.testing.assert_array_equal(z["side_units"], [["V", "V"]])
            for w in range(len(x)):
                ref = z[f"reference_{w}"]
                np.testing.assert_allclose(ref[0, :, :256], x[w], atol=1e-11)
                self.assertTrue(np.isnan(ref[..., 256:]).all())
                np.testing.assert_array_equal(np.isnan(ref), np.isnan(z[f"window_{w}"]))
        np.savez(path, data=-x, **metadata)
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            decode_and_qc_bundle(self.bundle, runtime=rt)
        # Historical bundles are readable, but cannot establish reference identity.
        manifest = result["manifest"]
        del manifest["source_sha256"]
        (self.bundle / "manifest.json").write_text(json.dumps(manifest))
        self.assertIn("fingerprint", str(decode_and_qc_bundle(self.bundle, runtime=rt)["warnings"]))

    @patch("brainmu_mcp.braintoken.encoder._render_qc_figure")
    def test_every_observed_optode_slot_contributes_to_physical_qc(self, _plot):
        entry = registry()["human/fnirs"]
        rng = np.random.default_rng(45)
        source = dict(fs=10., groups=["hbo", "hbr"], positions_hbo=["A"], positions_hbr=["A"],
                      data_hbo=rng.normal(0, 1e-6, (1, 300)), data_hbr=rng.normal(0, 1e-6, (1, 300)))
        source["data_hbr"][0, 5] = np.nan
        path = self.root / "fnirs.npz"
        np.savez(path, **source)
        # Only the second chromophore is reconstructed with inverted polarity.
        rt = self._mock_runtime(entry, lambda blocks, masks: [decoded])
        [prepared] = plan_windows(rt.get_tokenizer(), source, entry.key).prepare(0)
        decoded = prepared.input.copy()
        decoded[1] *= -1
        encode_neural_to_bundle(path, entry.key, self.bundle, runtime=rt)
        qc = decode_and_qc_bundle(self.bundle, save_reconstructed_physical=True, runtime=rt)
        with np.load(qc["reconstructed_physical_npz"]) as z:
            x, y = z["reference_0"], z["window_0"]
            corrs = []
            for slot, row in zip(z["channel_slots"], z["channel_rows"]):
                valid = np.isfinite(x[slot, row])
                corrs.append(np.corrcoef(x[slot, row, valid], y[slot, row, valid])[0, 1])
        np.testing.assert_allclose(corrs, [1., -1.])
        actual = qc["qc_metrics"]["physical_domain"]
        self.assertEqual(actual["n_channel_windows"], 2)
        self.assertAlmostEqual(actual["median_channel_pearson_r"], np.median(corrs), places=5)
        self.assertAlmostEqual(actual["p10_channel_pearson_r"], np.percentile(corrs, 10), places=5)

    def test_spectral_error_uses_all_complete_normalized_meg_slots(self):
        wave = np.sin(2 * np.pi * 10 * np.arange(400) / 400)
        x = np.broadcast_to(wave, (3, 1, len(wave)))
        mask = np.ones_like(x, bool)
        y = x.copy()
        y[2] *= -1

        def ratio():
            return _band_error_ratio(x, y, mask, 400., len(wave))["Physiological_0.5_45Hz"]

        self.assertAlmostEqual(ratio(), 4 / 3, places=4)
        mask[0] = False
        self.assertAlmostEqual(ratio(), 2.)
        mask[2, 0, 8] = False
        self.assertAlmostEqual(ratio(), 0.)

    def test_validation_and_encoding_share_one_grid_parser(self):
        path = self.root / "eeg.npz"
        raw = np.random.default_rng(37).normal(0, 1e-5, (2, 1280))
        named = dict(groups=["eeg"], data_eeg=raw, fs_eeg=128., channel_names_eeg=["C3", "C4"])
        np.savez(path, **named, data=raw[:1], fs=256.)
        with patch("brainmu_mcp.braintoken.encoder.get_runtime", side_effect=AssertionError("unexpected model access")):
            self.assertIn("Ambiguous", str(validate_prepared_npz(path, "human/eeg")["errors"]))
            self.assertIn("Ambiguous", str(encode_neural_to_bundle(path, "human/eeg", self.bundle)["errors"]))
        np.savez(path, **named)
        summary = validate_prepared_npz(path, "human/eeg")["summary"]
        rt = self._mock_runtime(registry()["human/eeg"], None)
        manifest = encode_neural_to_bundle(path, "human/eeg", self.bundle, runtime=rt)["manifest"]
        self.assertEqual(summary["eeg"]["shape"][0], manifest["n_channels"])
        self.assertEqual(summary["eeg"]["fs_hz"], manifest["selected_rate_hz"])
        for key in ("unit", "unit_eeg"):
            np.savez(path, **named, **{key: "uV"})
            self.assertIn("Convert", str(validate_prepared_npz(path, "human/eeg")["errors"]))

    def test_multigroup_duration_is_checked_in_seconds(self):
        path = self.root / "nirs.npz"
        rng = np.random.default_rng(31)
        for shape in ((1,), (2, 1)):
            source = dict(groups=["hbo", "hbr"], positions_hbo=["S"], positions_hbr=["S"],
                          fs_hbo=10., fs_hbr=5., data_hbo=rng.normal(0, 1e-6, (*shape, 300)))
            np.savez(path, **source, data_hbr=rng.normal(0, 1e-6, (*shape, 150)))
            self.assertFalse(validate_prepared_npz(path, "human/fnirs")["errors"])
            np.savez(path, **source, data_hbr=rng.normal(0, 1e-6, (*shape, 300)))
            self.assertIn("same duration", str(validate_prepared_npz(path, "human/fnirs")["errors"]))
            self.assertIn("same duration", str(encode_neural_to_bundle(path, "human/fnirs", self.bundle)["errors"]))

    def test_window_summary_excludes_self_similarity(self):
        for n, expected in ((1, None), (2, 0.)):
            self._inspection_bundle(manifest=dict(time_span_s=[0., n]), window_times_s=np.arange(n)[:, None] + [0, 1],
                                    window_token_offsets=np.arange(n + 1), obs_masks=np.ones((n, 1), bool))
            np.save(self.bundle / "window_prequant_mean.npy", np.eye(n))
            dynamics = summarize_neural_bundle(self.bundle)["temporal_dynamics"]
            self.assertEqual(dynamics["mean_inter_window_cosine_similarity"], expected)

    def test_partial_tail_uses_sample_counts(self):
        entry = registry()["human/eeg"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: entry.max_tokens)
        raw = np.ones((1, 256 * 31))
        plan = plan_windows(tok, dict(data=raw, fs=256.), entry.key, 60.)
        self.assertEqual(plan.extra["effective_window_s"], 15.)
        self.assertEqual(plan.extra["effective_stride_s"], 15.)
        np.testing.assert_array_equal(plan.arrays["window_partial"], [False, False, True])
        self.assertIn("15 s", str(plan.grid_warnings(60., None, 0.625)))
        plan = plan_windows(tok, dict(data=raw, fs=256.), entry.key, 10., 1.)
        self.assertEqual(plan.extra["n_partial_windows"], 9)
        path = self.root / "eeg.npz"
        np.savez(path, data=raw[:, :100] * 1.e-6, fs=256.)
        minimum = validate_prepared_npz(path, entry.key)["summary"]["training_minimum_window_s"]
        plan = plan_windows(tok, dict(data=raw[:, :100], fs=256.), entry.key)
        self.assertIn("training minimum of 0.625 s", str(plan.grid_warnings(None, None, minimum)))

    def test_validation_checks_later_windows_and_filtered_data(self):
        path = self.root / "signal.npz"
        signal = np.random.default_rng(13).normal(0, 1e-5, (2, 1, 256))
        np.savez(path, data=signal[0], fs=256., bandpass_hz=[1, 45], sample_clean_mask=np.ones(256, bool))
        self.assertIn("brainmu_clean_input", str(validate_prepared_npz(path, "human/eeg")["errors"]))
        signal[1] = np.nan
        np.savez(path, data=signal, fs=256.)
        self.assertIn("window 1", str(validate_prepared_npz(path, "human/eeg")["errors"]))
        np.savez(path, data=signal[:, 0], variable="emg", fs=256.)
        self.assertIn("window 1", str(validate_prepared_npz(path, "behavior/continuous")["errors"]))
        np.savez(path, data=signal[0, 0], variable="emg", fs=-1.)
        self.assertIn("positive", str(validate_prepared_npz(path, "behavior/continuous")["errors"]))
        times = np.arange(256) / 256.
        times[100:] += 1.
        np.savez(path, data=signal[0, 0], variable="emg", timestamps_s=times)
        self.assertIn("Gap", str(validate_prepared_npz(path, "behavior/continuous")["warnings"]))

    def test_fnirs_pairing_uses_mapped_positions_without_warning_text(self):
        path = self.root / "nirs.npz"
        raw = np.random.default_rng(123).normal(0, 1e-6, (2, 300))
        z = dict(fs=10., groups=["hbo", "hbr"], data_hbo=raw, data_hbr=-raw, positions_hbo=["A", "B"])
        with patch("warnings.warn"):
            np.savez(path, **z, positions_hbr=["B", "A"])
            self.assertFalse(validate_prepared_npz(path, "human/fnirs")["errors"])
            np.savez(path, **z, positions_hbr=["A", "C"])
            self.assertIn("optode pair mismatch", str(validate_prepared_npz(path, "human/fnirs")["errors"]))

    def test_batches_do_not_prepare_the_rest_of_the_run(self):
        seen = []

        def prepare(w):
            seen.append(w)
            return [object() for _ in range(3)]

        batches = _batches(WindowPlan(np.zeros((1000, 2)), prepare, [], {}), 4)
        self.assertEqual([row[:2] for row in next(batches)], [(0, 0), (0, 1), (0, 2), (1, 0)])
        self.assertEqual(seen, [0, 1])
        self.assertEqual(next(batches)[0][:2], (1, 1))
        self.assertEqual(seen, [0, 1, 2])

    def test_continuous_plan_matches_full_resampling(self):
        entry = registry()["mouse/eeg"]
        tok = SimpleNamespace(entry=lambda _: entry, window_tokens=lambda _: entry.max_tokens)
        raw = np.random.default_rng(7).normal(0, 1e-5, (1, 900)).astype(np.float32)
        raw[:, 255:259] = np.nan
        for fs, stride in [(256.0, 0.5), (250.0, 0.503)]:
            group = pp.GroupSignal("eeg", raw, fs, unit="V")
            plan = plan_windows(tok, {"data": raw, "fs": fs}, entry.key, 1.0, stride)
            for i, (start, end) in enumerate(plan.times):
                reference = pp.prepare_grid(entry, [group], window_start_s=start, n_time=round((end - start) * fs))[0]
                actual = plan.prepare(i)[0]
                for name in ("input", "mask", "physical_scale", "physical_offset"):
                    np.testing.assert_array_equal(getattr(reference, name), getattr(actual, name))

    def test_timestamped_behavior_uses_one_clock(self):
        entry = registry()["behavior/continuous"]
        tok = SimpleNamespace(entry=lambda _: entry)
        data = np.sin(np.arange(850)) * 1e-5
        ts = 2 + np.arange(len(data)) / 250.0
        ts[251:] += 0.01
        plan = plan_windows(tok, dict(data=data, variable="emg", unit="V", timestamps_s=ts), entry.key, 1.0)
        self.assertEqual(plan.times[1, 0], ts[250])
        self.assertEqual(plan.times[1, 1], ts[500])
        intervals = plan.token_times(1, np.array([0, 1, 31]), 8, 8 / 250)
        np.testing.assert_array_equal(intervals, [[ts[250], ts[258]], [ts[258], ts[266]], [ts[498], ts[500]]])
        expected = pp.prepare_behavior(entry, "emg", data, timestamps=ts, unit="V", n_time=250, start_sample=250)
        np.testing.assert_array_equal(plan.prepare(1)[0].input, expected.input)

    def test_pre_sliced_windows_never_truncate(self):
        path = self.root / "sleep.npz"
        x = np.random.default_rng(8).normal(0, 1e-5, (1, 1, 7680)).astype("float32")
        np.savez(path, data=x, fs=256, unit="V", window_times_s=[[0, 30]])
        with patch("brainmu_mcp.braintoken.encoder.get_runtime", side_effect=AssertionError("unexpected model access")):
            result = encode_neural_to_bundle(path, "human/eeg", self.bundle)
            self.assertIn("exceeds 15 s", result["errors"][0])
        self.assertFalse(validate_prepared_npz(path, "human/eeg", rate_hz=128)["errors"])
        np.savez(path, data=x[:, :, :3840], fs=256, unit="V", window_times_s=[[15, 0]])
        self.assertIn("window_times_s", validate_prepared_npz(path, "human/eeg")["errors"][0])
        np.savez(path, data=np.ones((1, 7681)), fs=256, variable="emg", unit="V")
        self.assertIn("7680 samples", validate_prepared_npz(path, "behavior/continuous")["errors"][0])
