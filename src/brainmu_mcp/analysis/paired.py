"""Reference features on the same physical intervals as the token windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import welch

from ..array_io import open_npz
from ..representations.alignment import intervals, left_edge


def _bandpower(x, fs, bad):
    """Per-channel natural log power. Impute bad channels within this window only."""
    if bad.all() or not np.isfinite(x[~bad]).all():
        raise ValueError("Bandpower requires finite samples on at least one unmasked channel.")
    n = min(x.shape[1], round(2 * fs))
    if fs < 90 or n < 2:
        raise ValueError("Five-band power requires a sample rate of at least 90 Hz and two samples.")
    f, psd = welch(x[~bad], fs, window="hann", nperseg=n, noverlap=n // 2)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    mask = [(f >= a) & (f < b) for a, b in bands]
    if not all(m.any() for m in mask):
        raise ValueError("Window too short to resolve all five frequency bands.")
    power = np.stack([psd[:, m].sum(axis=1) * (fs / n) for m in mask], axis=1)
    result = np.empty((len(x), 5), np.float32)
    result[~bad] = np.log(np.maximum(power, 1e-30))
    if bad.any():
        result[bad] = np.median(result[~bad], axis=0)
    return result.ravel()


def paired_features(path, session, bounds_s, bad_channels, *, mode="bandpower"):
    """Read one [channels, time] recording. Return one flattened feature row per requested [start, end)."""
    windows = intervals(bounds_s, "bounds_s")
    if mode not in ("bandpower", "temporal") or len(bad_channels) != len(windows):
        raise ValueError("Choose bandpower or temporal and supply a bad-channel list per window.")
    with open_npz(Path(path).expanduser()) as z:
        if z["session_id"].item() != session.row["session_id"]:
            raise ValueError("Reference session_id differs from the token session.")
        fs = float(z["fs"].item())
        data, names = z["data"], z["channel_names"]
        if (not np.isfinite(fs) or fs <= 0 or data.ndim != 2 or not data.size or data.dtype.kind not in "iuf"
                or names.shape != (len(data),) or names.dtype.kind != "U"
                or len(set(names)) != len(data) or not all(name.strip() for name in names)):
            raise ValueError("Expected positive fs, numeric data [C,T] and unique nonempty channel_names [C].")
        ts = (np.asarray(z["timestamps_s"], dtype=float) if "timestamps_s" in z else
              np.arange(data.shape[1]) / fs + float(z.get("t_start_s", 0.)))
        if ts.shape != data.shape[1:] or not np.isfinite(ts).all():
            raise ValueError("Expected a finite timestamp for each sample.")
        steps = np.diff(ts)
        if (steps <= 0).any():
            raise ValueError("Expected strictly increasing timestamps_s.")
        # A requested edge may fall inside a gap even if all selected samples are contiguous.
        gaps = np.flatnonzero(steps > 1.5 / fs)
        gap_start, gap_end = ts[gaps] + 1 / fs, ts[gaps + 1]
        if mode == "bandpower":
            expected = [c["channel_name"] for c in session.channels]
            if len(expected) != len(names) or set(names) != set(expected):
                raise ValueError("Reference channel_names must match the token session.")
            positions = {name: i for i, name in enumerate(names)}
            order = [positions[name] for name in expected]
            static_bad = np.array([c["is_bad_session"] for c in session.channels], dtype=bool)
        rows = []
        for i, (lo, hi) in enumerate(windows):
            edges = np.linspace(lo, hi, 11) if mode == "temporal" else np.array([lo, hi])
            idx = np.searchsorted(ts, left_edge(edges))
            a, b = idx[0], idx[-1]
            if (b <= a or lo < left_edge(ts[0]) or ts[-1] + 1 / fs < left_edge(hi)
                    or ((gap_start < left_edge(hi)) & (lo < left_edge(gap_end))).any()):
                raise ValueError(f"Reference window {i} lacks full coverage or crosses a sampling gap.")
            if mode == "temporal":
                # Auxiliary channels have their own montage. EEG bad-channel indices do not apply.
                x = np.asarray(data[:, a:b], dtype=np.float32)
                if (np.diff(idx) == 0).any() or not np.isfinite(x).all():
                    raise ValueError("Temporal control requires ten nonempty bins of finite samples.")
                means = np.stack([part.mean(axis=1) for part in np.split(x, idx[1:-1] - a, axis=1)], axis=1)
                rows.append((means - means.mean(axis=1, keepdims=True)).ravel())
            else:
                bad = static_bad.copy()
                for j in bad_channels[i]:
                    if not isinstance(j, (int, np.integer)) or not 0 <= j < len(bad):
                        raise ValueError(f"Invalid bad-channel index in window {i}.")
                    bad[j] = True
                rows.append(_bandpower(data[order, a:b].astype(np.float32, copy=False), fs, bad))
        return np.stack(rows)
