"""Paired ID decoding, run integrity and BrainRosetta's patch-only clock."""
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from brainmu_mcp._braintoken import preprocess as pp
from brainmu_mcp._braintoken.registry import registry
from brainmu_mcp.braintoken.joint import (
    _restore_maps,
    joint_metadata,
    reconstruct_fmri,
    reconstruct_fmri_patches,
)


class ToyTokenizer:
    sha256 = "test_weights"
    device = "cpu"

    def entry(self, key):
        t = 2 if key.endswith("_dynamic") else 1
        return SimpleNamespace(key=key, canvas=(t, 2, 2, 2), patch=(t, 1, 1, 1), in_channels=3 - t)

    def from_ids(self, key, ids, token_mask, *, checkpoint_sha256):
        assert checkpoint_sha256 == self.sha256
        return SimpleNamespace(entry=key, ids=ids, token_mask=token_mask)

    def decode(self, encoded, masks):
        decoded = []
        for e, mask in zip(encoded, masks):
            value = np.zeros_like(mask, dtype=np.float32)
            if e.entry.endswith("_static"):
                value[0], value[1] = 0.5, np.log(2)
            else:
                value[0, 0] = e.ids[0, 0].item()
                value[0, 1] = value[0, 0] + 1
            decoded.append(value * mask)
        return decoded


def _bundle(path, key, pairs, *, bad_id=False):
    path.mkdir(exist_ok=True)
    n = len(pairs)
    mask = np.zeros((3, 2, 2), bool)
    mask[1:, 0, 0] = True
    cells = mask[1:][None]
    ids = np.repeat(np.asarray(pairs)[:, 0] + 1, 2)[:, None] * np.ones((1, 8), int)
    if bad_id:
        ids[-1, 0] = 4096
    manifest = dict(
        entry=key, asset_sha256=ToyTokenizer.sha256, run_sha256="test_source", run_shape=[3, *mask.shape],
        tr_s=1.5, t_start_s=0.696, brain_mask_voxels=2, space="template", affine=np.diag([2, 2, 2, 1]).tolist(),
        template_affine_checked=True, normalization_scope="whole_run",
        volume_placement=dict(source=[[1, 3], [0, 2], [0, 2]], destination=[[0, 2]] * 3),
        fmri_normalization=dict(global_mean=100, global_std=10, median_std=2, std_floor=0.5),
        n_windows=n, blocks_per_window=1, total_tokens=n * 2, grid_shape=cells.shape,
        patch_shape=ToyTokenizer().entry(key).patch,
    )
    (path / "manifest.json").write_text(json.dumps(manifest))
    np.savez(path / "tokens_and_side.npz", brain_mask=mask, frame_pairs=pairs,
             window_times_s=np.asarray(pairs) * 1.5 + 0.696, ids_flat=ids,
             token_masks=np.tile(cells.reshape(1, 1, -1), (n, 1, 1)), grid_shape=cells.shape,
             coordinates_flat=np.tile(np.argwhere(cells), (n, 1)), window_token_offsets=np.arange(n + 1) * 2)


class JointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.d, self.s, self.out = root / "dynamic", root / "static", root / "output.npz"
        self.tok = ToyTokenizer()
        self.rt = SimpleNamespace(lock=nullcontext(), get_tokenizer=lambda entry: self.tok)

    def test_reverse_released_normalization_before_quantization(self):
        run = np.random.default_rng(73).normal(100, 7, (4, 3, 2, 2)).astype(np.float32)
        stats = pp.volume_statistics(run, np.ones(run.shape[1:], bool))
        meta = joint_metadata(SimpleNamespace(run=run, stats=stats))
        self.assertEqual(meta, joint_metadata(SimpleNamespace(run=np.asfortranarray(run), stats=stats)))
        self.assertNotEqual(meta, joint_metadata(SimpleNamespace(run=run[::-1], stats=stats)))
        static = pp.prepare_volume(registry()["human/fmri_static"], stats, tr_s=1.5)
        dynamic = pp.prepare_volume(registry()["human/fmri_dynamic"], stats, frames=run[:2], tr_s=1.5)
        mask = static.mask[0, 0]
        mean, scale = _restore_maps(static.input, mask, meta["fmri_normalization"])
        observed = mean + scale * dynamic.input[0][:, mask]
        np.testing.assert_allclose(observed, run[:2, stats.brain_mask], atol=1e-5)

    def test_reorder_windows_undo_placement_and_strip_tail(self):
        _bundle(self.d, "human/fmri_dynamic", [[2, 3], [0, 2]])
        _bundle(self.s, "human/fmri_static", [[0, 3]])
        result = reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        self.assertEqual(result["run_shape"], [3, 3, 2, 2])
        with np.load(self.out) as z:
            self.assertTrue(z["template_affine_checked"])
            self.assertEqual(z["t_start_s"], 0.696)
            self.assertEqual(z["tr_s"], 1.5)
            np.testing.assert_array_equal(z["frame_pairs"], [[0, 2], [2, 3]])
            run = z["run"]
            np.testing.assert_allclose(run[:, 1:, 0, 0], [[109, 109], [113, 113], [117, 117]])
            self.assertFalse(run[:, ~z["brain_mask"]].any())
        with self.assertRaisesRegex(ValueError, "new .npz"):
            reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)

    def test_reject_unpaired_or_incomplete_bundles(self):
        _bundle(self.s, "human/fmri_static", [[0, 3]])
        for pairs in ([[0, 2]], [[0, 2], [1, 3]], [[0, 1], [2, 3]]):
            _bundle(self.d, "human/fmri_dynamic", pairs)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        _bundle(self.d, "human/fmri_dynamic", [[0, 2], [2, 3]], bad_id=True)
        with self.assertRaisesRegex(ValueError, "token IDs"):
            reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        manifest = self.s / "manifest.json"
        original = json.loads(manifest.read_text())
        for k in ("run_sha256", "asset_sha256", "space", "fmri_normalization", "volume_placement"):
            manifest.write_text(json.dumps({**original, k: "different"}))
            with self.assertRaisesRegex(ValueError, k):
                reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        manifest.write_text(json.dumps({k: v for k, v in original.items() if k != "run_sha256"}))
        with self.assertRaisesRegex(ValueError, "Re-encode"):
            reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        self.assertFalse(self.out.exists())

    def test_indexed_reconstruction_never_invents_skipped_frames(self):
        _bundle(self.d, "human/fmri_dynamic", [[2, 3], [0, 1]])
        _bundle(self.s, "human/fmri_static", [[0, 3]])
        for root in (self.d, self.s):
            path = root / "manifest.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "frame_indices": [0, 2]}))
        result = reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        self.assertEqual(result["output_key"], "frames")
        self.assertEqual(result["output_shape"], [2, 3, 2, 2])
        with np.load(self.out) as z:
            self.assertNotIn("run", z)
            self.assertEqual(z["n_frames"], 3)
            np.testing.assert_array_equal(z["frame_indices"], [0, 2])
            np.testing.assert_array_equal(z["frame_pairs"], [[0, 1], [2, 3]])
            np.testing.assert_allclose(z["frames"][:, 1:, 0, 0], [[109, 109], [117, 117]])
        for root in (self.d, self.s):
            path = root / "manifest.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "frame_indices": [0, 1]}))
            with self.assertRaisesRegex(ValueError, "frame_indices"):
                reconstruct_fmri(self.d, self.s, self.out.with_name("bad.npz"), runtime=self.rt)

    def test_invalid_reconstruction_leaves_no_partial_file(self):
        _bundle(self.d, "human/fmri_dynamic", [[0, 2], [2, 3]])
        _bundle(self.s, "human/fmri_static", [[0, 3]])
        decode = self.tok.decode

        def broken_tail(encoded, masks):
            values = decode(encoded, masks)
            if encoded[0].entry.endswith("_dynamic"):
                values[-1][:] = np.nan
            return values

        self.tok.decode = broken_tail
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            reconstruct_fmri(self.d, self.s, self.out, runtime=self.rt)
        self.assertFalse(self.out.exists())

    def test_patch_only_support_and_closed_timestamps(self):
        static = np.zeros((2, 2, 2, 8), np.uint16)
        static[:, 0, 0, 0] = 1
        ids = np.stack([static, 3 * static], axis=-2)
        meta = dict(
            tokenizer_entry="human/fmri_dynamic", tr_s=1.5, source_volume_shape=[3, 2, 2],
            center_crop_slices=[[1, 3], [0, 2], [0, 2]],
            token_timestamps=dict(interval="closed_[first_sample_time_s,last_sample_time_s]"),
            static_stats=dict(tokenizer_entry="human/fmri_static", active_brain_cells=2,
                              slots=["mean_map", "log_sigma_map"],
                              normalization=dict(global_mean=100, global_std=10, std_median=2, std_floor=0.5)),
        )
        args = dict(sample_start_s=5.5, n_frames=3, token_info=meta, runtime=self.rt,
                    output_npz_path=self.out, weights_sha256=self.tok.sha256)
        times = [[0.5, 2], [3.5, 3.5]]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            reconstruct_fmri_patches(ids, static, [[0.5, 2], [3.5, 5]], **args)
        with self.assertRaisesRegex(ValueError, "support"):
            reconstruct_fmri_patches(ids * 0, static, times, **args)
        result = reconstruct_fmri_patches(ids, static, times, **args)
        self.assertEqual(result["support"], "patch_only")
        with np.load(self.out) as z:
            self.assertNotIn("brain_mask", z)
            np.testing.assert_array_equal(z["patch_mask"], static.any(-1))
            np.testing.assert_allclose(z["frame_times_s"], [6, 7.5, 9])
            np.testing.assert_allclose(z["cropped_run"][:, :, 0, 0], [[109, 109], [113, 113], [117, 117]])
