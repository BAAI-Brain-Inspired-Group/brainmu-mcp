"""Backward-compatible window budget metadata on newly exported tokenizer assets."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from brainmu_mcp._braintoken.loading import _sha256, checkpoint_config
from brainmu_mcp._braintoken.registry import registry
from brainmu_mcp.braintoken.checkpoints import ASSET_CONTRACT, LEGACY_LIMITS, LegacyTokenizer, load

HUMAN_SHA = checkpoint_config("human")["weights"]["sha256"]


def tokenizer(tmp_path, *, asset_hash, species="human", budget=None, weight_state="ema"):
    entries = {key: entry for key, entry in registry().items() if entry.species == species}
    spec = {"species": species, "weight_state": weight_state}
    if budget is not None:
        spec["window_token_budget"] = budget
    config = checkpoint_config(species)
    config["weights"].update(sha256=asset_hash, state=weight_state)
    return LegacyTokenizer(SimpleNamespace(entries=entries), tmp_path, config, spec)


def test_known_asset_without_metadata_keeps_full_window_budgets(tmp_path):
    tok = tokenizer(tmp_path, asset_hash=HUMAN_SHA)
    assert tok.window_token_budget is None
    assert tok.window_tokens("human/eeg") == 15360
    assert tok.window_tokens("human/ieeg") == 15360
    assert tok.window_tokens("human/meg") == 14400
    assert tok.window_tokens("human/fnirs") == 640


@pytest.mark.parametrize("weight_state", ["ema", "model"])
def test_new_asset_metadata_selects_budget_independently_of_hash(tmp_path, weight_state):
    known_hash = HUMAN_SHA
    tok = tokenizer(tmp_path, asset_hash=known_hash,
                    budget={"human/eeg": 2560, "human/meg": 7200}, weight_state=weight_state)
    assert tok.weight_state == weight_state
    assert tok.window_tokens("human/eeg") == 2560
    assert tok.window_tokens("human/ieeg") == 2560       # omitted: registry cap
    assert tok.window_tokens("human/meg") == 7200
    assert tok.window_tokens("human/fnirs") == 640         # omitted: registry cap


def test_metadata_free_legacy_asset_keeps_registry_cap(tmp_path):
    tok = tokenizer(tmp_path, asset_hash="0" * 64)
    assert tok.window_token_budget is None
    assert tok.window_tokens("human/eeg") == 2560
    assert tok.window_tokens("human/ieeg") == 2560
    assert tok.window_tokens("human/meg") == 3840
    assert tok.window_tokens("human/fnirs") == 640


def test_window_tokens_covers_every_affected_dynamic_modality(tmp_path):
    expected = {
        "human": ("human/eeg", "human/ieeg", "human/meg", "human/fnirs"),
        "monkey": ("monkey/eeg", "monkey/ieeg", "monkey/spike", "monkey/calcium"),
        "mouse": ("mouse/eeg", "mouse/calcium", "mouse/spike"),
    }
    for species, keys in expected.items():
        budgets = {key: LEGACY_LIMITS.get(key, registry()[key].max_tokens) for key in keys}
        tok = tokenizer(tmp_path / species, asset_hash=species * 8, species=species, budget=budgets)
        assert tok.window_token_budget == budgets
        for key in keys:
            assert tok.window_tokens(key) == budgets[key]


def test_public_prepare_uses_metadata_budget(tmp_path):
    tok = tokenizer(tmp_path, asset_hash="4" * 64, budget={"human/eeg": 2560})
    data = np.random.default_rng(7).standard_normal((128, 5000)).astype(np.float32) * 20e-6
    [obs] = tok.prepare("human/eeg", data, 250.0)
    assert obs.n_time == 1280
    with pytest.raises(ValueError, match=r"n_time 3841 outside 1\.\.1280"):
        tok.prepare("human/eeg", data, 250.0, n_time=3841)


def test_non_grid_and_non_dynamic_entries_do_not_use_the_map(tmp_path):
    budgets = {key: registry()[key].max_tokens for key in
               ("human/eeg", "human/fmri_dynamic", "human/fmri_static")}

    with pytest.raises(ValueError, match=r"does not apply to entry 'human/fmri_dynamic'"):
        tokenizer(tmp_path, asset_hash="1" * 64, budget=budgets)

    tok = tokenizer(tmp_path, asset_hash="2" * 64, budget={"human/eeg": 5120})
    assert tok.window_tokens("human/fmri_dynamic") == registry()["human/fmri_dynamic"].max_tokens
    assert tok.window_tokens("human/fmri_static") == registry()["human/fmri_static"].max_tokens


@pytest.mark.parametrize("budget, message", [
    ([], "must be an object"),
    ({"human/unknown": 2560}, "unknown entry"),
    ({"human/eeg": True}, "integer in 2560\\.\\.15360"),
    ({"human/eeg": 5120.0}, "integer in 2560\\.\\.15360"),
    ({"human/eeg": 2559}, "integer in 2560\\.\\.15360"),
    ({"human/eeg": registry()["human/eeg"].max_tokens + 1}, "integer in 2560\\.\\.15360"),
])
def test_malformed_window_budget_is_rejected(tmp_path, budget, message):
    with pytest.raises(ValueError, match=message):
        tokenizer(tmp_path, asset_hash="3" * 64, budget=budget)


def test_empty_map_uses_registry_budgets_everywhere(tmp_path):
    tok = tokenizer(tmp_path, asset_hash=HUMAN_SHA, budget={})
    assert tok.window_token_budget == {}
    for key in ("human/eeg", "human/ieeg", "human/meg", "human/fnirs"):
        assert tok.window_tokens(key) == LEGACY_LIMITS.get(key, registry()[key].max_tokens)


def test_new_field_remains_covered_by_exact_asset_checksums(tmp_path):
    spec = {"species": "human", "encoding": {}, "window_token_budget": {"human/eeg": 2560}}
    (tmp_path / "encoding_spec.json").write_text(json.dumps(spec))
    (tmp_path / "ema.safetensors").write_bytes(b"not used before the checksum gate")
    complete = {"contract": ASSET_CONTRACT, "sha256": "0" * 64,
                "encoding_spec_sha256": "0" * 64}
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="encoding identity mismatch"):
        load(tmp_path)

    complete["encoding_spec_sha256"] = _sha256(tmp_path / "encoding_spec.json")
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="content identity mismatch"):
        load(tmp_path)
