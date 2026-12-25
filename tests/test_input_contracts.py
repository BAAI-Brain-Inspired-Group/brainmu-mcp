"""MCP input conventions that differ from direct calls to BrainToken."""

from types import SimpleNamespace

import numpy as np

from brainmu_mcp import _braintoken as bt
from brainmu_mcp.braintoken.contracts import describe_entry, get_contracts_payload
from brainmu_mcp.braintoken.validator import validate_prepared_npz
from brainmu_mcp.braintoken.windows import plan_windows


def test_contracts_expose_the_official_geometry_and_vocabulary():
    contracts = get_contracts_payload(include_behavior_vocab=True)
    for key in contracts["entries_summary"]:
        info = describe_entry(key)
        tokens = np.prod(np.array(info["canvas_shape"]) // info["patch_shape"])
        assert info["full_window_max_tokens"] == tokens
        if info["layout"] == "grid_2d":
            assert info["representation"] == "none"
    vocab = contracts["behavior_vocabulary"]
    assert set(vocab["admitted_variables"]) == set(bt.behavior_variables())
    assert vocab["admitted_variables"]["psg_spo2"]["range"] == [0, 100]


def test_behavior_timestamps_take_precedence_and_spo2_defaults_to_percent(tmp_path):
    path = tmp_path / "oxygen.npz"
    key = "behavior/continuous"
    data = np.linspace(96, 99, 32)
    times = 3 + np.arange(data.size) / 4
    inputs = dict(data=data, timestamps_s=times, fs=5, variable="psg_spo2")
    np.savez(path, **inputs)
    assert not validate_prepared_npz(path, key)["errors"]
    plan = plan_windows(SimpleNamespace(entry=bt.get_entry), inputs, key)
    [window] = plan.prepare(0)
    assert window.rate_hz == 4
    assert window.physical_units == [["%"]]
    np.testing.assert_allclose(window.to_physical(window.input)[0, 0, :data.size], data)

    inputs["data"] = data / 100
    np.savez(path, **inputs)
    assert "percentage points" in str(validate_prepared_npz(path, key)["errors"])
