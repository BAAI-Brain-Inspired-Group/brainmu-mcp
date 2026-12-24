"""Offline v1 archive fixtures. No weights, recordings or credentials required."""
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brainmu_mcp.analysis.decoding_suite import run_multivariable_decoding
from brainmu_mcp.analysis.probe import _default_feature_tier, _load_neural_features
from brainmu_mcp.brainrosetta.archive import Session, import_session, inspect_dataset, iter_windows
from brainmu_mcp.representations.bundle import inspect_bundle
from brainmu_mcp.representations.selection import select_neural_tokens


def _add(tar, name, data):
    if isinstance(data, np.ndarray):
        f = io.BytesIO()
        np.save(f, data)
        data = f.getvalue()
    else:
        data = json.dumps(data).encode()
    member = tarfile.TarInfo(name)
    member.size = len(data)
    tar.addfile(member, io.BytesIO(data))


class RosettaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "sessions" / "one"
        self.folder.mkdir(parents=True)
        self.out = self.root / "out"
        tok = self.root / "tokenizer"
        tok.mkdir()
        book = np.eye(8, dtype="f")[np.tile(np.arange(4096) % 8, (8, 1))]
        np.savez(tok / "codebook.npz", codebook_normalized=book)
        spec = dict(weights_sha256="a"*64, codebook="tokenizer/codebook.npz",
                    codebook_metadata="tokenizer/codebook_metadata.json")
        (tok / "codebook_metadata.json").write_text(json.dumps(dict(spec, species="human")))
        row = dict(session_id="one", subject_id="sub", path="sessions/one", modalities=["eeg"], data_files=["x.tar"])
        manifest = dict(schema_version="neurotoken_dataset_v1", dataset_name="fixture", tokenizer=spec, species="human",
                        num_sessions=2, modalities=["eeg"], sessions=[row, dict(row, session_id="two", path="sessions/two")])
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        channels = [dict(channel_name=k, row=r, slot=0, channel_type="eeg", is_bad_session=k == "C",
                         brain_region=k.lower(), x=0.1, y=0., z=0.) for r, k in enumerate("ABC")]
        (self.folder / "channels.json").write_text(json.dumps(channels))
        axes = [dict(name="position_patch", size=2, patch_size=2, n_channels=3),
                dict(name="time_patch", patch_size=2), dict(name="codebook", size=8, codebook_size=4096)]
        token = dict(tokenizer_entry="human/eeg", channels_file="channels.json", slots=["eeg"], sfreq_hz=4.,
                     token_id=dict(axes=axes, member="<sample_id>.ids.npy"),
                     token_timestamps=dict(member="<sample_id>.times.npy",
                                           interval="closed_[first_sample_time_s,last_sample_time_s]"),
                     summary=dict(n_samples=4, n_time_tokens=12))
        self.meta = dict(row, schema_version="neurotoken_session_v1", species="human", tokens={"eeg": token})
        self.write_meta()
        self.archive()

    def write_meta(self):
        (self.folder / "token_metadata.json").write_text(json.dumps(self.meta))

    def archive(self, *, anchored=True, duplicate=False, prefix="s", invalid=False, values=("left", "right")):
        with tarfile.open(self.folder / "x.tar", "w") as tar:
            for i in range(4):
                info = dict(is_bad=i == 1, split="train", original_data_shape={"eeg": [3, 5]},
                            sample_interval_metadata={"expert_rejected_trial": i == 2},
                            sample_bad_channels={"eeg": [1]})
                if anchored:
                    info["start_time_seconds"] = 10. + 2*i
                key = f"{prefix}{i}."
                _add(tar, key + "sample_info.json", info)
                e = dict(type="cue", value=values[0], start_time=.2, end_time=1.2)
                _add(tar, key + "events_info.json", [e, dict(e, value=values[1], start_time=.5)] if i != 3 else [])
                x = np.zeros((2, 3, 8), dtype=np.uint16)
                x[0, 1] = np.arange(8)
                if i == 3 and invalid:
                    x[0, 0, 1] = 4096
                _add(tar, key + "ids.npy", x)
                if duplicate:
                    _add(tar, key + "ids.npy", x)
            for i in range(4):
                _add(tar, f"{prefix}{i}.times.npy", np.array([[0., .25], [.5, .75], [1., 1.]]))

    def test_download_inventory_grouped_and_missing_shards(self):
        import shutil

        from brainmu_mcp.brainrosetta.download import _files, _inventory

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = _inventory(self.root, [Path("manifest.json")])
            self.assertFalse(report["archives"])
            self.assertIn("Incomplete", report["warnings"][0])
            shutil.copytree(self.folder, self.folder.parent / "two")
            (self.folder.parent / "two/token_metadata.json").write_text(json.dumps(dict(self.meta, session_id="two")))
            for group in ["a", "b"]:
                shutil.copytree(self.root, root / group)
            alias = self.root / "alias"
            alias.symlink_to(root, target_is_directory=True)
            *_, manifests = _files(root)
            result = _inventory(alias, manifests)
            self.assertEqual({a["dataset_dir"] for a in result["archives"]}, {str(alias / k) for k in "ab"})
            self.assertFalse(result["warnings"])
            (root / "a/sessions/one/x.tar").write_bytes(b"")
            result = _inventory(root, manifests)
            self.assertEqual([a["dataset_dir"] for a in result["archives"]], [str(root / "b")])
            self.assertIn("Empty", result["warnings"][0])
            self.assertIn("a/manifest.json", result["warnings"][0])

    def test_import_marks_truncated_requests_but_not_token_rounding(self):
        # Sample support is [0, 1.25). Cues begin at .2 and .5 seconds.
        report = import_session(self.root, "one", self.out, event_type="cue", event_window_s=[-.5, .75])
        self.assertEqual(report["n_windows"], 2)
        self.assertEqual(report["incomplete_windows"], 1)
        self.assertIn("window_incomplete", report["warnings"][0])
        self.assertEqual(inspect_bundle(self.out)["incomplete_windows"], 1)
        with np.load(self.out / "tokens_and_side.npz") as z:
            np.testing.assert_array_equal(z["window_incomplete"], [True, False])
            np.testing.assert_allclose(z["window_requested_times_s"], [[9.7, 10.95], [10., 11.25]])
        selection = self.root / "selection.npz"
        select_neural_tokens(self.out, selection, trial_ids=["s0#0"])
        with np.load(selection) as z:
            np.testing.assert_array_equal(z["window_incomplete"], [True])
        s = Session(self.root, "one")
        self.assertEqual([w.incomplete for w in iter_windows(s, event_type="cue", time_mode="contained")],
                         [False, False])
        self.assertEqual([w.incomplete for w in iter_windows(s, event_type="cue", event_window_s=[0, 1])],
                         [False, True])

    def test_event_targets_preserve_test_first_archive_split(self):
        from brainmu_mcp.analysis.readouts import compare_neural_representations

        self.meta["tokens"]["eeg"]["summary"].update(n_samples=8, n_time_tokens=24)
        self.write_meta()
        with tarfile.open(self.folder / "x.tar", "w") as tar:
            for i in range(8):
                key = f"e{i}."
                info = dict(is_bad=False, split="test" if i < 2 else "train", original_data_shape={"eeg": [3, 5]},
                            start_time_seconds=float((i + 6) % 8) * 2, sample_bad_channels={"eeg": []})
                _add(tar, key + "sample_info.json", info)
                _add(tar, key + "events_info.json", [dict(type="cue", value=i % 2, start_time=0., end_time=1.)])
                _add(tar, key + "ids.npy", np.full((2, 3, 8), i % 2, dtype=np.uint16))
                _add(tar, key + "times.npy", np.array([[0., .25], [.5, .75], [1., 1.]]))
        result = import_session(self.root, "one", self.out, event_type="cue")
        self.assertEqual(result["event_target_split"]["n_train"], 6)
        target = result["event_targets_npz_path"]
        with np.load(target) as z:
            np.testing.assert_array_equal(z["fold"], [0, 0] + [-1] * 6)
        report = compare_neural_representations(self.out, target, "classification", representations=["ids"])
        self.assertEqual(report["n_test"], 2)
        self.assertEqual(report["scores"][0]["balanced_accuracy"], 1.)

    def test_event_target_type_and_trial_alignment(self):
        from brainmu_mcp.analysis.window_cv import match_target_rows, target_fields

        def load():
            return import_session(self.root, "one", self.out, event_type="cue", target_kind="regression")

        with self.assertRaisesRegex(ValueError, "numeric"):
            load()
        self.archive(values=("NaN", "0.1"))
        with self.assertRaisesRegex(ValueError, "finite"):
            load()
        self.archive(values=(.125, "0.25"))
        load()
        meta = inspect_bundle(self.out)
        self.assertEqual(meta["target_kind"], "regression")
        with np.load(meta["event_targets_npz_path"]) as z:
            self.assertEqual(target_fields(z), {"targets": {"kind": "regression", "label": "cue"}})
            np.testing.assert_array_equal(z["targets"], [.125, .25])
            times = z["window_times_s"]
            self.assertEqual(match_target_rows(self.out, meta, times, z), "timestamps+trial_id")
            with self.assertRaisesRegex(ValueError, "trial_id"):
                match_target_rows(self.out, meta, times, {**z, "trial_id": z["trial_id"][::-1]})

    def test_missing_labels_are_never_exported_as_classes(self):
        for missing in (None, "  ", float("nan")):
            with self.subTest(missing=missing):
                self.archive(values=(0, missing))
                report = inspect_dataset(self.root, "one", event_type="cue")
                self.assertEqual(report["event_examples"]["cue"], ["0"])
                self.assertEqual(report["event_coverage"]["rows"][0]["omitted_entries"], 1)
                with self.assertRaisesRegex(ValueError, "Missing label for s0#1"):
                    import_session(self.root, "one", self.out, event_type="cue")
                self.assertFalse((self.out / "event_targets.npz").exists())
        self.archive(values=(0, "None"))
        import_session(self.root, "one", self.out, event_type="cue")
        with np.load(self.out / "event_targets.npz") as z:
            np.testing.assert_array_equal(z["labels"], ["0", "None"])

    def test_import_and_selection(self):
        catalog = inspect_dataset(self.root)
        self.assertEqual((catalog["catalog_sessions"], catalog["local_sessions"]), (2, 1))
        self.assertEqual(inspect_dataset(self.root, "one", limit=1)["sample_ids"], ["s0"])
        report = import_session(self.root, "one", self.out, event_type="cue")
        self.assertEqual(report["skipped"], dict(bad_samples=1, expert_rejected=1, no_event=1, empty_windows=0))
        self.assertEqual((report["n_windows"], report["total_tokens"]), (2, 4))
        with np.load(self.out / "event_targets.npz") as z:
            np.testing.assert_array_equal(z["labels"], ["left", "right"])
            np.testing.assert_array_equal(z["trial_id"], ["s0#0", "s0#1"])
            self.assertEqual(json.loads(z["target_meta_json"].item())["labels"],
                             dict(label="cue", kind="classification"))
            np.testing.assert_array_equal(z["groups"], ["s0", "s0"])
            np.testing.assert_allclose(z["window_times_s"], [[10.5, 11.25]]*2)
        f = self.root / "selected.npz"
        select_neural_tokens(self.out, f, trial_ids=["s0#0"], channels=["A"], regions=["a"], representation="codevec")
        with np.load(f) as z:
            np.testing.assert_array_equal(z["ids"], [np.arange(8), np.zeros(8)])
            np.testing.assert_array_equal(z["codevec"][0], np.eye(8).ravel())
            np.testing.assert_array_equal(z["token_times_s"], [[10.5, 11], [11, 11.25]])
            np.testing.assert_array_equal(z["window_split"], ["train"])
            np.testing.assert_array_equal(z["window_sample_id"], ["s0"])
        self.assertEqual(_default_feature_tier(self.out), "codevec")
        x, _, _ = _load_neural_features(self.out, "codevec", for_cv=True)
        np.testing.assert_allclose(x[0], (np.eye(8) + np.eye(8)[[0]]).ravel() / 2)
        with self.assertRaisesRegex(ValueError, "codevec"):
            _load_neural_features(self.out, "prequant")
        for ch in ["B", "C"]:
            sel = select_neural_tokens(self.out, self.root / f"{ch}.npz", channels=[ch])
            self.assertEqual(sel["n_tokens"], 0)
        with self.assertRaises(FileExistsError):
            import_session(self.root, "one", self.out)

    def test_catalog_paging_quality_and_sample_relative_events(self):
        report = inspect_dataset(self.root, limit=1)
        self.assertEqual(report["local_session_ids"], ["one"])
        self.assertIsNone(report["next_local_offset"])
        self.assertEqual(report["next_offset"], 1)
        session = inspect_dataset(self.root, "one", offset=1, limit=2)
        self.assertEqual(session["sample_count"], 4)
        self.assertEqual(session["sample_ids"], ["s1", "s2"])
        self.assertEqual(session["next_offset"], 3)
        self.assertEqual(session["event_type_count"], 1)
        self.assertEqual(session["event_types"], [])
        session = inspect_dataset(self.root, "one")
        self.assertEqual(session["tokens"]["eeg"]["sample_duration_range_s"], [1.25, 1.25])
        self.assertEqual(session["tokens"]["eeg"]["sample_qc"],
                         dict(accepted=2, bad_samples=1, expert_rejected=1))
        self.assertEqual(session["events"]["cue"]["entries"], 6)
        np.testing.assert_allclose(session["events"]["cue"]["duration_range_s"], [.7, 1.])
        (self.folder / "x.tar").unlink()
        self.assertEqual(inspect_dataset(self.root)["local_session_ids"], [])
        with self.assertRaisesRegex(ValueError, "import_brainrosetta_session"):
            select_neural_tokens(self.root, self.root / "selection.npz")

    def test_event_coverage_uses_local_page_and_full_single_session(self):
        self.assertNotIn("event_coverage", inspect_dataset(self.root))
        one = inspect_dataset(self.root, "one", event_type="cue", offset=2, limit=1)
        self.assertEqual(one["sample_ids"], ["s2"])
        self.assertEqual(one["event_coverage"]["rows"], [
            dict(subject_id="sub", session_id="one", split="train", modality="eeg",
                 entries=6, accepted=2, label_counts={"left": 1, "right": 1}, omitted_entries=0)
        ])
        self.cohort()
        (self.root / "sessions" / "p0-train" / "x.tar").unlink()
        page = inspect_dataset(self.root, offset=1, limit=2, event_type="cue")
        self.assertEqual(page["next_local_offset"], 3)
        rows = page["event_coverage"]["rows"]
        self.assertEqual([r["session_id"] for r in rows], page["local_session_ids"])
        self.assertEqual([r["split"] for r in rows], ["train", "test"])
        self.assertTrue(all(r["subject_id"] == "p1" and r["label_counts"] == {"0": 2, "1": 2} for r in rows))
        empty = inspect_dataset(self.root, event_type="absent", limit=1)["event_coverage"]["rows"]
        self.assertEqual((empty[0]["entries"], empty[0]["accepted"]), (0, 0))

    def test_event_coverage_checks_each_modality_and_bounds_label_counts(self):
        path = self.root / "manifest.json"
        doc = json.loads(path.read_text())
        doc["sessions"][0]["modalities"].append("fnirs")
        doc["modalities"].append("fnirs")
        path.write_text(json.dumps(doc))
        self.meta["modalities"].append("fnirs")
        self.meta["tokens"]["fnirs"] = dict(self.meta["tokens"]["eeg"], tokenizer_entry="human/fnirs")
        self.write_meta()
        # The archive contains only sample and event metadata. No neural arrays are needed.
        with tarfile.open(self.folder / "x.tar", "w") as tar:
            for split in ("train", "test"):
                _add(tar, split + ".sample_info.json", dict(
                    is_bad=False, split=split, is_bad_by_modality={"fnirs": split == "test"}))
                values = [*range(17), "x" * 129, 0]
                _add(tar, split + ".events_info.json", [dict(type="cue", value=v) for v in values])
        rows = inspect_dataset(self.root, event_type="cue")["event_coverage"]["rows"]
        self.assertEqual(len(rows), 4)
        for row in rows:
            rejected = row["modality"] == "fnirs" and row["split"] == "test"
            self.assertEqual(row["entries"], 19)
            self.assertEqual(row["accepted"], 0 if rejected else 19)
            self.assertEqual(row["omitted_entries"], 0 if rejected else 2)
            self.assertEqual(row["label_counts"].get("0"), None if rejected else 2)
            self.assertEqual(sum(row["label_counts"].values()) + row["omitted_entries"], row["accepted"])

    def test_event_coverage_rejects_invalid_requests_and_missing_events(self):
        with self.assertRaisesRegex(ValueError, "event_type"):
            inspect_dataset(self.root, event_type=" ")
        with tarfile.open(self.folder / "x.tar", "a") as tar:
            _add(tar, "incomplete.sample_info.json", {})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            inspect_dataset(self.root, event_type="cue")

    def add_segments(self, wrong_boundary=False):
        self.meta["tokens"]["eeg"]["segment_stats"] = dict(member="<sample_id>.stats.json")
        self.write_meta()
        with tarfile.open(self.folder / "x.tar", "a") as tar:
            for i in range(4):
                rows = [dict(start_token_index=0, end_token_index=2, start_sample_index=0, end_sample_index=4,
                             mean=[-1., 2., 3.], scale=[4., 5., 6.]),
                        dict(start_token_index=1 if wrong_boundary else 2, end_token_index=3, start_sample_index=4,
                             end_sample_index=5, mean=[10., 20., 30.], scale=[7., 8., 9.])]
                _add(tar, f"s{i}.stats.json", rows)

    def test_segment_context_is_shared_across_event_windows(self):
        self.add_segments()
        session = Session(self.root, "one")
        window = next(iter_windows(session, event_type="cue", event_window_s=[.3, .7]))
        np.testing.assert_allclose(window.context_bounds_s, [10., 11.])
        result = import_session(self.root, "one", self.out, event_type="cue")
        self.assertEqual((result["n_segments"], result["n_windows"], result["n_samples"]), (2, 2, 1))
        inventory = inspect_bundle(self.out)
        self.assertEqual(inventory["token_representations"], ["ids", "codevec"])
        self.assertEqual(inventory["normalization"]["representation"], "segment_stats")
        self.assertEqual(inventory["windows_overlapping_earlier"], 1)
        self.assertEqual(inventory["n_samples"], 1)
        dst = self.root / "selection.npz"
        select_neural_tokens(self.out, dst, representation=["segment_stats", "codevec"])
        with np.load(dst) as z:
            np.testing.assert_array_equal(z["segment_indices"], [0, 1, 0, 1])
            np.testing.assert_allclose(z["segment_times_s"], [[10., 11.], [11., 11.25]])
            np.testing.assert_array_equal(z["segment_channel_valid"], [[True, False, False]] * 2)
            np.testing.assert_array_equal(z["segment_mean"][:, 0], [-1., 10.])
            np.testing.assert_array_equal(z["segment_scale"][:, 0], [4., 7.])
            self.assertTrue(np.isnan(z["segment_mean"][:, 1:]).all())
            np.testing.assert_allclose(z["window_event_end_s"], [11.2, 11.2])
        subset = self.root / "subset.npz"
        select_neural_tokens(self.out, subset, time_range_s=[11.1, 11.15])
        with np.load(subset) as z:
            np.testing.assert_array_equal(z["segment_indices"], [0, 0])
            np.testing.assert_array_equal(z["source_segment_indices"], [1])
            np.testing.assert_allclose(z["segment_times_s"], [[11., 11.25]])
            self.assertNotIn("segment_mean", z)
        with self.assertRaisesRegex(ValueError, "segment_stats"):
            select_neural_tokens(self.out, self.root / "side.npz", representation="side_info")

    def test_invalid_segment_indices_do_not_publish(self):
        self.add_segments(wrong_boundary=True)
        with self.assertRaisesRegex(ValueError, "Segment bounds"):
            import_session(self.root, "one", self.out)
        self.assertFalse(any(self.out.iterdir()))

    def test_center_and_containment(self):
        s = Session(self.root, "one")
        w = next(iter_windows(s, event_type="cue", time_mode="contained"))
        self.assertEqual(len(w.ids), 1)
        np.testing.assert_array_equal(w.grid_means(s)[0, 0], np.eye(8).ravel())
        self.assertTrue(np.isnan(w.grid_means(s)[1]).all())
        np.testing.assert_array_equal(w.code_frequencies()[:, :8], np.eye(8))
        import_session(self.root, "one", self.out)
        for mode, n in [("center", 2), ("contained", 1), ("overlap", 3)]:
            result = select_neural_tokens(self.out, self.root / f"{mode}.npz", time_range_s=[10.2, 11.2], time_mode=mode)
            self.assertEqual(result["n_tokens"], n)

    def test_missing_origin(self):
        self.archive(anchored=False)
        result = import_session(self.root, "one", self.out)
        self.assertEqual(result["clock_source"], "trial_order")
        with self.assertRaisesRegex(ValueError, "physical time"):
            select_neural_tokens(self.out, self.root / "query.npz", time_range_s=[0., 1.])

    def test_invalid_inputs_do_not_publish(self):
        for kwargs in [dict(invalid=True), dict(duplicate=True), dict(prefix="../s")]:
            with self.subTest(kwargs):
                self.archive(**kwargs)
                with self.assertRaises(ValueError):
                    import_session(self.root, "one", self.out)
                self.assertFalse(any(self.out.iterdir()))
        self.archive()
        self.meta["tokens"]["eeg"]["summary"]["n_samples"] += 1
        self.write_meta()
        with self.assertRaisesRegex(ValueError, "count"):
            import_session(self.root, "one", self.out)
        self.assertFalse(any(self.out.iterdir()))
        (self.root / "tokenizer/codebook_metadata.json").write_text('{"weights_sha256":"other"}')
        with self.assertRaisesRegex(ValueError, "weight"):
            Session(self.root, "one")

    def cohort(self, *, one_session=False):
        """Four people, two classes, each session contains four labelled trials."""
        path = self.root / "manifest.json"
        doc = json.loads(path.read_text())
        rows = []
        for i in range(4):
            sub = f"p{i}"
            for day in (["train" if i < 2 else "test"] if one_session else ["train", "test"]):
                sid = f"{sub}-{day}"
                folder = self.root / "sessions" / sid
                folder.mkdir()
                row = dict(doc["sessions"][0], subject_id=sub, session_id=sid, path="sessions/" + sid)
                rows.append(row)
                (folder / "token_metadata.json").write_text(json.dumps(dict(self.meta, **row)))
                (folder / "session_metadata.json").write_text(json.dumps({"Subject": {"ID": sub, "group": i % 2}}))
                channels = json.loads((self.folder / "channels.json").read_text())
                channels[-1]["is_bad_session"] = False
                (folder / "channels.json").write_text(json.dumps(channels))
                with tarfile.open(folder / "x.tar", "w") as tar:
                    for j in range(4):
                        key = f"e{j}."
                        info = dict(is_bad=False, split=day, start_time_seconds=2*j, original_data_shape={"eeg": [3, 5]},
                                    sample_bad_channels={"eeg": []})
                        event = dict(start_time=0., end_time=1., type="cue", value=str(j % 2))
                        x = np.full((2, 3, 8), j % 2 + 2*(i % 2), dtype=np.uint16)
                        _add(tar, key + "sample_info.json", info)
                        _add(tar, key + "events_info.json", [event])
                        _add(tar, key + "ids.npy", x)
                        _add(tar, key + "times.npy", np.array([[0., .25], [.5, .75], [1., 1.]]))
        path.write_text(json.dumps(dict(doc, sessions=rows, num_sessions=len(rows))))

    def test_subject_folds_reject_conflicting_archive_identities(self):
        self.cohort()
        folder = self.root / "sessions" / "p0-test"
        for filename, key in (("token_metadata.json", "subject_id"), ("session_metadata.json", "ID")):
            with self.subTest(filename=filename):
                path = folder / filename
                original = path.read_text()
                data = json.loads(original)
                data.get("Subject", data)[key] = "p1"
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "differs from the catalog for p0-test"):
                    run_multivariable_decoding(self.root, cohort=dict(scheme="subject", event_type="cue"),
                                               output_dir=self.out)
                path.write_text(original)

    def test_cohort_controls_and_predictions(self):
        self.cohort()
        session = inspect_dataset(self.root, "p0-test")
        self.assertEqual(session["splits"], ["test"])
        self.assertEqual(session["event_examples"]["cue"], ["0", "1"])
        self.assertIn("group", session["subject_fields"])
        opts = dict(event_type="cue", test_split="test", scheme="within_subject",
                    windows_s={"first": [0., .5], "second": [.5, 1.]}, time_bins=1, time_mode="contained")
        report = run_multivariable_decoding(self.root, cohort=opts, output_dir=self.out)
        for result in report["windows"].values():
            self.assertEqual(result["n_test"], 16)
            self.assertEqual(result["scores"], dict(mean=1., spatial=1., frequency=1.))
            self.assertTrue(all(f["shared_subjects"] == 1 for f in result["folds"]))
        with np.load(report["predictions_path"]) as z:
            test = z["fold"] >= 0
            np.testing.assert_array_equal(test, z["split"] == "test")
            for pred in (z["w0_pred_frequency"], z["w1_pred_frequency"]):
                np.testing.assert_array_equal(z["labels"][test], pred[test])
                np.testing.assert_array_equal(pred == "", ~test)
        with self.assertRaises(FileExistsError):
            run_multivariable_decoding(self.root, cohort=opts, output_dir=self.out)

    def test_event_targets_are_ready_for_classification(self):
        self.cohort()
        bundle = import_session(self.root, "p0-train", self.out, event_type="cue")
        result = run_multivariable_decoding(bundle["bundle_dir"], targets_npz_path=bundle["event_targets_npz_path"],
                                             output_dir=self.root / "classification", n_shifts=1)
        self.assertEqual(result["status"], "ok")

    def test_one_vote_per_person(self):
        self.cohort(one_session=True)
        opts = dict(subject_label="group", scheme="original", test_split="test", time_bins=2)
        report = run_multivariable_decoding(self.root, cohort=opts, output_dir=self.out)
        result = report["windows"]["event"]
        self.assertEqual((result["n_windows"], result["n_observations"], result["n_test"]), (16, 4, 2))
        self.assertEqual(result["folds"][0]["shared_subjects"], 0)
        self.assertEqual(result["scores"]["spatiotemporal"], 1.)

    def test_incompatible_cohort_settings_and_subject_overlap(self):
        self.cohort()
        opts = dict(subject_label="group", scheme="original", test_split="test")
        for params, error in [
            (opts, "Conflicting"),
            (dict(opts, scheme="subject"), "omit|Omit"),
            (dict(opts, train_split="test"), "distinct"),
            (dict(opts, event_type="cue", windows_s={"x": [0., 2.]}), "incomplete_window"),
            (dict(scheme="subject", event_type="cue", classes=["0", "not-present"]), "classes"),
        ]:
            with self.subTest(params), self.assertRaisesRegex(ValueError, error):
                run_multivariable_decoding(self.root, cohort=params, output_dir=self.out)
            self.assertFalse(self.out.exists())
