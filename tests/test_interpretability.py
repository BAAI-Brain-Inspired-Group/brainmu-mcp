"""Timing and spatial provenance without weights or stored analysis reports."""
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from brainmu_mcp.analysis.interpretability import (
    _region_features,
    interpret_task_representations,
)
from brainmu_mcp.analysis.stages import assign_stages, window_axis
from brainmu_mcp.analysis.trajectories import analyze_latent_trajectories


class InterpretationTests(unittest.TestCase):
    def test_plot_edges_follow_observed_centers(self):
        edges, _ = window_axis(np.array([1, 3, 5, 9]))
        np.testing.assert_array_equal(edges, [0, 2, 4, 7, 11])
        edges, label = window_axis(np.array([4, 1]))
        np.testing.assert_array_equal(edges, [-0.5, 0.5, 1.5])
        self.assertEqual(label, "Window index")

    def test_half_open_stages_gaps_and_repeated_labels(self):
        stages = [
            {"label": "a", "start_s": 0, "end_s": 1},
            {"label": "b", "start_s": 1, "end_s": 2},
            {"label": "a", "start_s": 3, "end_s": 4},
        ]
        ids, names = assign_stages(np.array([-0.01, 0, 0.99, 1, 2, 3.5, 4]), stages)
        np.testing.assert_array_equal(ids, [-1, 0, 0, 1, -1, 0, -1])
        self.assertEqual(names, ["a", "b"])
        stages[1]["start_s"] = 0.95
        with self.assertRaisesRegex(ValueError, "overlap"):
            assign_stages(np.array([1.0]), stages)

    def test_mixed_patch_and_missing_channel(self):
        # First window observes both regions in a single patch. The second observes only B.
        z = dict(channel_regions=np.array(["A", "B"]), channel_rows=np.array([0, 1]),
                 channel_slots=np.array([0, 0]), token_sensor_bits=np.array([[192], [64]], np.uint8),
                 window_token_offsets=[0, 1, 2])
        manifest = dict(entry="human/eeg", row_labels=["C3", "C4"], patch_shape=[2, 8],
                        blocks_per_window=1, grid_shape=[1, 1])
        means, focus, rows, source = _region_features(
            z, manifest, np.array([[1.], [3.]]), np.zeros((2, 2), int), np.zeros(2, int), np.zeros(2, int), 2
        )
        np.testing.assert_array_equal(means["A"][:, 0], [1, np.nan])
        np.testing.assert_array_equal(means["B"][:, 0], [1, 3])
        np.testing.assert_array_equal(focus, [True, False])
        self.assertEqual(rows, [0])
        self.assertEqual(source, "channel_regions")

    def test_relative_token_stages_and_second_block_exemplar(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = dict(entry="mouse/eeg", row_labels=["L", "R"], selected_rate_hz=256,
                        representations_saved=["prequant"], blocks_per_window=2, grid_shape=[1, 2])
        # Each mouse EEG channel occupies a separate block with the same local coordinates.
        meta = dict(window_times_s=[[30, 30.0625]], window_token_offsets=[0, 4],
                    block_token_offsets=[[0, 2, 4]], grid_shape=[1, 2],
                    token_times_s_flat=np.array([[30., 30.03125], [30.03125, 30.0625]] * 2),
                    coordinates_flat=np.array([[0, 0], [0, 1]] * 2),
                    token_sensor_bits=np.full((4, 1), 128, np.uint8), channel_rows=[0, 1],
                    channel_slots=[0, 0], channel_regions=["", "Right"],
                    token_masks=np.ones((1, 2, 2), bool), obs_masks=np.ones((1, 2, 1, 1, 16), bool),
                    physical_scale=np.ones((1, 2, 1, 1, 1)), physical_offset=np.zeros((1, 2, 1, 1, 1)),
                    ids_flat=np.arange(32).reshape(4, 8))
        np.save(root / "prequant_flat.npy", np.arange(256).reshape(4, 64).astype(np.float32))
        np.save(root / "codevec_flat.npy", np.arange(16).reshape(4, 4).astype(np.float32))
        np.savez(root / "tokens_and_side.npz", **meta)
        stages = [{"label": "first", "start_s": 0., "end_s": 0.03125}]

        def decode(encoded, masks):
            self.assertEqual(encoded[0].ids[0, 0].item(), 16)
            return [np.zeros_like(masks[0], float)]

        def from_ids(key, ids, mask, *, checkpoint_sha256):
            self.assertEqual((key, checkpoint_sha256), (manifest["entry"], "test"))
            self.assertEqual(len(ids), mask.sum())
            return SimpleNamespace(ids=ids)

        tok = SimpleNamespace(sha256="test", from_ids=from_ids, decode=decode)
        runtime = SimpleNamespace(lock=nullcontext(), get_tokenizer=lambda k: tok)
        with patch("brainmu_mcp.analysis.interpretability._render_interpretability_figure") as draw:
            (root / "manifest.json").write_text(json.dumps(dict(manifest, patch_shape=[1, 8])))
            report = interpret_task_representations(root, root, stages=stages, runtime=runtime, n_token_clusters=1)
            self.assertEqual(report["stage_origin_s"], 30.0)
            self.assertEqual(report["stage_token_counts"], {"first": 1})
            self.assertEqual(report["unassigned_tokens"], 1)
            self.assertEqual(draw.call_args.kwargs["row_cell_activity"].shape, (2, 1))
            self.assertEqual(report["waveform_template_physical_profiles"]["Template #1"]["channel"], "R")

            # Legacy bundles use the registry patch and lack sensor metadata.
            (root / "manifest.json").write_text(json.dumps(manifest))
            np.savez(root / "tokens_and_side.npz", **{k: v for k, v in meta.items()
                                                       if not k.startswith(("physical_", "channel_", "token_sensor"))})
            report = interpret_task_representations(root, root, stages=stages, n_token_clusters=1)
            self.assertEqual(report["analysis_context"]["patch_shape"], [1, 8])
            self.assertEqual(report["stage_token_counts"], {"first": 2})

    def test_trajectory_stage_json_uses_window_center_and_preserves_gaps(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        stages = [{"label": "task", "start_s": 1.5, "end_s": 2.5}]
        np.savez(root / "targets.npz", stage_json=json.dumps(stages), modality_names=[])
        times = 100 + np.column_stack((np.arange(4), np.arange(1, 5)))
        arrays = np.eye(4), times, {"entry": "human/meg"}
        with patch("brainmu_mcp.analysis.trajectories._load_neural_features", return_value=arrays), \
                patch("brainmu_mcp.analysis.trajectories._render_trajectory_figure"):
            report = analyze_latent_trajectories(root, root, feature_tier="prequant_and_side",
                                                 modalities_npz_path=root / "targets.npz")
        self.assertEqual(report["unassigned_windows"], 3)
        with np.load(root / "trajectories_data.npz") as out:
            np.testing.assert_array_equal(out["window_stage_idx"], [-1, 0, -1, -1])
            self.assertEqual(out["stage_origin_s"], 100.0)
