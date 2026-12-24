"""CPU tests of the training-time preprocessing (invented signals only; no weights, no GPU)."""
import math

import numpy as np
import pytest

import brainmu_tokenizer_v2 as bt
from brainmu_tokenizer_v2._vendor.data.registry import registry


def entry(key):
    return registry()[key]


def eeg(n_channels=19, seconds=20.0, fs=250.0, seed=0, scale=20e-6):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    x = rng.standard_normal((n_channels, t.size)) * scale
    x += scale * np.sin(2 * np.pi * 10 * t)[None]  # an invented 10 Hz rhythm
    return x.astype(np.float32)


def test_eeg_canvas_shape_rate_and_window():
    [obs] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", eeg(), 250.0))
    assert obs.input.shape == (1, 256, 3840) and obs.input.dtype == np.float32
    assert obs.rate_hz == 250.0                     # native rate, never snapped to 256
    assert obs.n_time == 3840                       # 19 rows -> 3 row cells -> canvas width
    assert obs.mask[0, :19, :3840].all() and not obs.mask[0, 19:].any()
    assert (obs.input[~obs.mask] == 0).all()        # padding is zero
    rows = obs.input[0, :19, :3840].astype(np.float64)
    assert np.allclose(rows.mean(1), 0, atol=1e-6) and np.allclose(rows.std(1), 1, atol=1e-5)


def test_rate_policy_refuses_upsampling_and_allows_lower_candidates():
    e, g = entry("human/eeg"), bt.GroupSignal("eeg", eeg(), 250.0)
    assert bt.rate_resolution(e, [g])["candidates_hz"] == [128.0, 250.0]
    with pytest.raises(bt.PreprocessError):
        bt.prepare_grid(e, g, rate_hz=256.0)
    [low] = bt.prepare_grid(e, g, rate_hz=128.0)
    assert low.rate_hz == 128.0 and low.n_time == 3840  # window = canvas; 20 s at 128 Hz fills 2,560

    assert low.mask[0, 0, :2560].all() and not low.mask[0, 0, 2560:].any()


def test_native_window_keeps_last_sample_before_right_padding():
    fs = 10.049241282283683
    x = np.arange(60, dtype=np.float32)[None]
    x[0, 41] = np.nan
    signal = bt.GroupSignal("dff", x, fs)
    [block] = bt.prepare_grid(entry("mouse/calcium"), signal, window_start_s=5 / fs, n_time=60)
    observed = np.isfinite(x[0, 5:])
    np.testing.assert_array_equal(block.mask[0, 0, :55], observed)
    assert not block.mask[0, 0, 55:].any()
    np.testing.assert_allclose(block.to_physical(block.input)[0, 0, :55][observed], x[0, 5:][observed], atol=1e-5)


def test_window_length_follows_rows_and_token_budget():
    e = entry("human/eeg")
    assert bt.window_length(e, n_rows=23, rate_hz=250.0, max_tokens=2560) == 3840      # a 2,560-token budget
    assert bt.window_length(e, n_rows=64, rate_hz=250.0, max_tokens=2560) == 2560
    assert bt.window_length(e, n_rows=128, rate_hz=250.0, max_tokens=2560) == 1280
    assert bt.window_length(entry("human/fnirs"), n_rows=40, rate_hz=10.0) == 304  # 30 s, multiple of 8


def test_full_window_is_the_whole_canvas():
    e = entry("human/eeg")
    # 128 rows -> 16 row cells; the whole canvas is 3,840 samples whatever the number of rows
    assert bt.window_length(e, n_rows=128, rate_hz=250.0) == 3840
    assert bt.window_length(e, n_rows=256, rate_hz=250.0) == 3840
    x = eeg(n_channels=128, seconds=20.0)
    [full] = bt.prepare_grid(e, bt.GroupSignal("eeg", x, 250.0))
    [short] = bt.prepare_grid(e, bt.GroupSignal("eeg", x, 250.0), n_time=1280)
    assert full.n_time == 3840 and short.n_time == 1280
    assert np.array_equal(full.mask[0, :128, :1280], short.mask[0, :128, :1280])
    # the whole canvas of every grid entry: scalp EEG / iEEG 15,360 tokens, MEG 14,400;
    # on every other grid entry the registry budget is already the whole canvas
    from brainmu_tokenizer_v2.preprocess import full_window_tokens
    wide = {"human/eeg": 15360, "human/ieeg": 15360, "monkey/eeg": 15360, "monkey/ieeg": 15360, "human/meg": 14400}
    for key, n in wide.items():
        assert full_window_tokens(entry(key)) == n and entry(key).max_tokens < n
    for key in ("human/fnirs", "monkey/spike", "monkey/calcium", "mouse/eeg", "mouse/calcium", "mouse/spike"):
        assert full_window_tokens(entry(key)) == entry(key).max_tokens, key
    from brainmu_tokenizer_v2.api import FULL_WINDOW_ASSETS
    assert FULL_WINDOW_ASSETS == {"46ee82ad8f13b152f353be8d86065c72c75051d3a48fd28956d82cd21fa98e1b",
                                  "da377c25e5a73e1d5003a7227cba4e9eb55c0f7ba998b7e8e993cfb437ebc021"}


def test_flat_channel_is_floored_not_amplified():
    x = eeg(n_channels=8)
    x[3] = 1e-3  # a constant channel (invented): offset only
    [obs] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", x, 250.0))
    scale = obs.window["window_scale"][0, :8, 0]
    floor = obs.window["window_group_floor"][0, 0, 0]
    assert math.isclose(scale[3], floor, rel_tol=1e-6)
    assert np.abs(obs.input[0, 3]).max() == 0.0     # centered constant / floor = 0
    assert math.isclose(floor, 0.05 * float(np.median(np.delete(obs.window["window_row_std"][0, :8, 0], 3))),
                        rel_tol=1e-3)


def test_missing_samples_are_masked_and_zero():
    x = eeg(n_channels=4)
    x[1, 1000:1500] = np.nan
    [obs] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", x, 250.0))
    assert not obs.mask[0, 1, 1000:1500].any() and (obs.input[0, 1, 1000:1500] == 0).all()
    valid = np.ones_like(x, bool); valid[2, :100] = False
    [obs2] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", x, 250.0, valid=valid))
    assert not obs2.mask[0, 2, :100].any()


def test_row_blocks_share_floor_and_window():
    x = eeg(n_channels=300, seconds=12.0)
    blocks = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", x, 250.0))
    assert len(blocks) == 2 and blocks[1].row_offset == 256 and blocks[1].total_rows == 300
    assert blocks[0].n_time == blocks[1].n_time == 3840   # the full window: the canvas width for every row block
    assert blocks[0].window["window_group_floor"][0, 0, 0] == blocks[1].window["window_group_floor"][0, 0, 0]


def test_to_physical_round_trip():
    x = eeg(n_channels=5)
    [obs] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", x, 250.0))
    back = obs.to_physical(obs.input)[0, :5, :obs.n_time]
    assert np.allclose(back, x[:, :obs.n_time], rtol=1e-5, atol=1e-11)


def test_downsampling_is_antialiased():
    fs, t = 1000.0, np.arange(10000) / 1000.0
    tone = np.stack([np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 20 * t)]).astype(np.float32) * 1e-5
    [obs] = bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", tone, fs), rate_hz=256.0)
    n = obs.n_time
    inside = slice(300, 2560 - 300)  # 10 s at 256 Hz, away from the record edges
    above_nyquist = obs.to_physical(obs.input)[0, 0, inside]
    in_band = obs.to_physical(obs.input)[0, 1, inside]
    assert np.abs(above_nyquist).max() < 1e-3 * np.abs(in_band).max() + 1e-12


def test_meg_elekta_triplets_share_rows():
    rng = np.random.default_rng(1)
    names_mag = ["MEG0111", "MEG0121"]
    names_grad = ["MEG0112", "MEG0113", "MEG0122", "MEG0123"]
    mag = bt.GroupSignal("mag", (rng.standard_normal((2, 3000)) * 1e-13).astype(np.float32), 300.0,
                         channel_names=names_mag)
    grad = bt.GroupSignal("grad_planar", (rng.standard_normal((4, 3000)) * 1e-11).astype(np.float32), 300.0,
                          channel_names=names_grad)
    [obs] = bt.prepare_grid(entry("human/meg"), [mag, grad])
    assert obs.rows == ["MEG011", "MEG012"]
    assert obs.mask[:, :2, :10].all() and not obs.mask[:, 2:].any()


def test_spike_counts_conserved_and_scaled_by_rms():
    rng = np.random.default_rng(2)
    counts = rng.poisson(0.2, size=(16, 2000)).astype(np.float32)   # 10 ms bins
    g = bt.GroupSignal("spike_count", counts, 100.0, bin_size_s=0.01)
    [obs] = bt.prepare_grid(entry("mouse/spike"), g, rate_hz=50.0)
    assert obs.rate_hz == 50.0 and obs.n_time == 120
    restored = obs.to_physical(obs.input)[0, :16, :120]
    assert np.allclose(restored.sum(1), counts[:, :240].sum(1), rtol=1e-5)  # 120 bins of 20 ms
    assert (obs.physical_offset == 0).all()                                 # not centered


def test_behavior_fixed_range_and_robust():
    e = entry("behavior/continuous")
    spo2 = np.full(9000, 97.0, np.float32)
    obs = bt.prepare_behavior(e, "psg_spo2", spo2, fs=1.0, unit="%")
    assert obs.extra["normalize"] == "fixed_range"
    assert math.isclose(float(obs.input[0, 0, 0]), (97 - 50) / 50, rel_tol=1e-6)
    wrong_unit = bt.prepare_behavior(e, "psg_spo2", spo2 / 100, fs=1.0, unit="%")  # a fraction instead of %
    assert float(wrong_unit.input[0, 0, 0]) < -0.95                                # squashed to the bottom
    like = np.full(9000, 0.99, np.float32)                                          # pose-tracking likelihoods: excluded
    for name in ("jaw_likelihood", "nose_likelihood", "target_bodypart_likelihood", "tongue_likelihood"):
        with pytest.raises(bt.PreprocessError):
            bt.prepare_behavior(e, name, like, fs=60.0)
    assert bt.prepare_behavior(e, "jaw_likelihood", like, fs=60.0, allow_excluded=True).extra["normalize"] == "fixed_range"
    rng = np.random.default_rng(3)
    speed = (rng.standard_normal(8000) * 3 + 10).astype(np.float32)
    obs2 = bt.prepare_behavior(e, "running_speed", speed, fs=30.0, unit="cm/s")
    assert obs2.n_time == 7680 and obs2.mask[0, 0].all()


def test_unknown_group_and_bad_shape_are_refused():
    e = entry("human/eeg")
    with pytest.raises(bt.PreprocessError):
        bt.prepare_grid(e, bt.GroupSignal("ecg", eeg(), 250.0))
    with pytest.raises(bt.PreprocessError):
        bt.prepare_grid(e, bt.GroupSignal("eeg", eeg()[0], 250.0))


def test_volume_statistics_and_placement():
    rng = np.random.default_rng(4)
    run = rng.standard_normal((6, 40, 44, 40)).astype(np.float32) + 100
    template = np.zeros((40, 44, 40), bool); template[5:35, 6:38, 5:35] = True
    stats = bt.volume_statistics(run, template)
    dyn = bt.prepare_volume(entry("human/fmri_dynamic"), stats, frames=run[2:4], tr_s=2.0)
    assert dyn.input.shape == (1, 2, 96, 96, 96) and dyn.mask.sum() == 2 * stats.brain_mask.sum()
    sta = bt.prepare_volume(entry("human/fmri_static"), stats, tr_s=2.0)
    assert sta.input.shape == (2, 1, 96, 96, 96)


def test_static_response_columns_scaled_by_group_rms():
    rng = np.random.default_rng(5)
    responses = (rng.standard_normal((20, 7)) * 0.3).astype(np.float32)    # 20 cells x 7 stimuli
    # monkey/calcium reads events only, so the dF/F static-response view is shown on mouse/calcium
    [obs] = bt.prepare_grid(entry("mouse/calcium"), bt.GroupSignal("dff", responses, 1.0), static_response=3)
    assert obs.n_time == 1 and obs.mask[0, :20, 0].all() and not obs.mask[0, :, 1:].any()
    rms = float(np.sqrt(np.mean(responses[:, 3].astype(np.float64) ** 2)))
    assert np.allclose(obs.input[0, :20, 0], responses[:, 3] / rms, rtol=1e-5)


def test_monkey_calcium_reads_events_only():
    """The monkey calcium entry is the events-only version (one Poisson slot, sensor group ``event``)."""
    e = entry("monkey/calcium")
    assert e.in_channels == 1 and set(e.accepts_groups) == {"event"}
    with pytest.raises(bt.PreprocessError, match="not accepted"):
        bt.prepare_grid(e, bt.GroupSignal("dff", np.zeros((4, 60), np.float32), 30.0))
    events = np.clip(np.random.default_rng(6).standard_normal((12, 60)) - 1.0, 0, None).astype(np.float32)
    [obs] = bt.prepare_grid(e, bt.GroupSignal("event", events, 30.0, unit="au"))
    assert obs.mask[0, :12].any() and (obs.physical_offset == 0).all()       # scale only, never centered


def test_transposed_continuous_array_warns():
    with pytest.warns(UserWarning, match="channels but only"):
        bt.prepare_grid(entry("human/eeg"), bt.GroupSignal("eeg", eeg(n_channels=4, seconds=1.0).T, 250.0))


def test_side_info_rows_time_and_physical_inverse():
    import brainmu_tokenizer_v2 as bt
    from brainmu_tokenizer_v2._vendor.data.registry import registry
    rng = np.random.default_rng(11)
    x = rng.normal(size=(4, 400)) * np.array([[1.0], [2.0], [4.0], [8.0]]) * 1e-5 + 3e-6
    names = ["C3", "C4", "Cz", "Pz"]
    [prep] = bt.prepare_grid(registry()["human/eeg"], bt.GroupSignal("eeg", x, 200.0, unit="V", channel_names=names),
                             rate_hz=200.0, n_time=400)
    info = bt.side_info(prep, coords={"C3": (-50, 0, 60), "C4": (50, 0, 60)}, subject="s1", session="e1", unit_rows=True)
    f = info.row_features
    assert f.shape[-1] == 4 and info.row_valid[0, :4].all() and not info.row_valid[0, 4:].any()
    group = prep.window["window_group_scale"][0, 0, 0]
    assert np.allclose(f[0, :4, 1], np.log(prep.window["window_scale"][0, :4, 0] / group), atol=1e-6)
    assert np.allclose(f[0, :4, 3], np.log(prep.window["window_row_std"][0, :4, 0] / group), atol=1e-6)
    assert np.isclose(info.group_log_scale[0], np.log(group)) and info.group_units[0] == "V"
    assert info.coords_known[:4].tolist() == [True, True, False, False]
    assert info.cell_start_s[1] - info.cell_start_s[0] == pytest.approx(8 / 200.0) and len(info.cell_start_s) == 50
    assert info.units[0] == "e1:C3"
    # physical values come back as physical_offset + physical_scale * normalized (centred EEG rows: offset = row mean)
    back = prep.to_physical(prep.input)[0, :4, :400]
    assert np.allclose(back, x, rtol=1e-5, atol=1e-11)


def test_physical_inverse_of_scale_only_rows():
    """Spike rows are scaled, not centred: the offset is 0 although the window mean is not, so the inverse is
    physical_offset + physical_scale * x and not window_mean + window_scale * x (invented counts and rates)."""
    import brainmu_tokenizer_v2 as bt
    from brainmu_tokenizer_v2._vendor.data.registry import registry
    entry = registry()["monkey/spike"]
    rng = np.random.default_rng(5)
    counts = rng.poisson(0.3, size=(5, 120)).astype(float)
    counts[1] = rng.poisson(0.05, 120)                      # a low-rate row
    for group, x, kw in (("spike_count", counts, {}), ("spike_rate", counts * 50.0, dict(bin_size_s=0.02))):
        [prep] = bt.prepare_grid(entry, bt.GroupSignal(group, x, 50.0, unit="count" if group == "spike_count" else "Hz", **kw),
                                 rate_hz=50.0, n_time=120)
        m = prep.mask[0, :5, :120]
        assert np.all(prep.physical_offset[0, :5, 0] == 0) and np.all(prep.window["window_mean"][0, :5, 0] > 0)
        back = prep.to_physical(prep.input)[0, :5, :120]
        assert np.allclose(np.where(m, back, 0), np.where(m, x, 0), rtol=1e-5, atol=1e-5)
        wrong = prep.window["window_mean"][0, :5, :1] + prep.window["window_scale"][0, :5, :1] * prep.input[0, :5, :120]
        assert np.abs(np.where(m, wrong - x, 0)).max() > 0.1     # the mean-plus-divisor reading is wrong for these rows


def test_fnirs_pairs_share_one_row_in_two_slots():
    """Formal human/fnirs: one canvas row per source-detector pair, HbO in slot 0 and HbR in slot 1 (invented signals)."""
    import warnings as _w
    e = registry()["human/fnirs"]
    rng = np.random.default_rng(3)
    pairs = [f"S{i}_D{i}" for i in range(5)]
    hbo = bt.GroupSignal("hbo", rng.normal(size=(5, 300)) * 1e-7, 10.0, unit="M", channel_names=pairs)
    hbr = bt.GroupSignal("hbr", rng.normal(size=(5, 300)) * 5e-8, 10.0, unit="M", channel_names=pairs)
    with _w.catch_warnings():
        _w.simplefilter("error")
        [p] = bt.prepare_grid(e, [hbo, hbr], rate_hz=10.0)
    assert p.rows == pairs
    occupied = p.mask[:, :5].any(-1)                      # [slot, row]
    assert occupied.all()
    # chromophore markers in the channel names are the slot, not the position (training rule)
    for fmt in ("{} {}", "{}_{}", "{}_{}"):
        named = [bt.GroupSignal(g.name, g.data, 10.0, unit="M",
                                channel_names=[fmt.format(x, g.name if fmt != "{}_{}" else g.name.upper()) for x in pairs])
                 for g in (hbo, hbr)]
        assert bt.prepare_grid(e, named, rate_hz=10.0)[0].rows == pairs
    # pair names that do not match between the groups: one slot per row, with a warning
    other = bt.GroupSignal("hbr", hbr.data, 10.0, unit="M", channel_names=[f"X{i}" for i in range(5)])
    with pytest.warns(UserWarning, match="hold only one of HbO / HbR"):
        [q] = bt.prepare_grid(e, [hbo, other], rate_hz=10.0)
    assert len(q.rows) == 10
