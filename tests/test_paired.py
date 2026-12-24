"""Raw and auxiliary feature alignment on known sample clocks."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import welch

from brainmu_mcp.analysis.paired import paired_features


class PairedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "raw.npz"
        self.session = SimpleNamespace(
            row={"session_id": "s"},
            channels=[dict(channel_name=k, is_bad_session=k == "C") for k in "ABC"],
        )
        x = np.random.default_rng(42).normal(size=(3, 500)).astype(np.float32)
        self.fields = dict(session_id="s", channel_names=list("BAC"), data=x, fs=100., t_start_s=5.)

    def test_masks_reordering_and_window_alignment(self):
        x = self.fields["data"]
        x[2] = np.nan
        x[0, 250:450] = np.nan
        np.savez(self.file, **self.fields)
        out = paired_features(self.file, self.session, [[5., 7.], [7.5, 9.5]], [[], [1]])
        freq, psd = welch(x[[1, 0], :200], 100., window="hann", nperseg=200)
        bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
        expected = np.stack([np.log(psd[:, (freq >= a) & (freq < b)].sum(axis=1) * .5)
                             for a, b in bands], axis=1)
        np.testing.assert_allclose(out[0, :10], expected.ravel())
        np.testing.assert_allclose(out[0, 10:], expected.mean(axis=0))
        np.testing.assert_array_equal(out[1], np.tile(out[1, :5], 3))
        with self.assertRaisesRegex(ValueError, "finite"):
            paired_features(self.file, self.session, [[7.5, 9.5]], [[]])

    def test_auxiliary_uses_own_channels_and_absolute_times(self):
        x = np.arange(400).reshape(2, 200)
        np.savez(self.file, session_id="s", data=x, channel_names=["E1", "E2"], fs=100.,
                 timestamps_s=7.25 + np.arange(200) / 100.)
        result = paired_features(self.file, self.session, [[8.25, 9.25]], [[0, 1]], mode="temporal")
        np.testing.assert_array_equal(result, np.tile(np.arange(-45, 46, 10), (1, 2)))

    def test_no_truncation_or_gap(self):
        ts = 5 + np.arange(500) / 100.
        ts[200:] += .01
        np.savez(self.file, **self.fields, timestamps_s=ts)
        for span in [[4., 7.], [6., 8.], [7., 9.], [7.005, 9.], [5., 7.005], [8., 10.011]]:
            with self.subTest(span=span), self.assertRaisesRegex(ValueError, "coverage"):
                paired_features(self.file, self.session, [span], [[]])
        valid = [[5., 7.], [7.01, 9.01], [8.006, 10.01]]
        self.assertEqual(paired_features(self.file, self.session, valid, [[], [], []]).shape, (3, 15))

    def test_edges_between_samples(self):
        np.savez(self.file, **self.fields)
        bounds = [[5.004, 7.004], [5.01, 7.01]]
        out = paired_features(self.file, self.session, bounds, [[], []])
        np.testing.assert_array_equal(out[0], out[1])

    def test_mismatched_metadata(self):
        for values in [dict(session_id="other"), dict(channel_names=list("AAC")),
                       dict(channel_names=list("ABCX")), dict(channel_names=list("ABD")), dict(fs=0.)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                np.savez(self.file, **(self.fields | values))
                paired_features(self.file, self.session, [[5., 7.]], [[]])
