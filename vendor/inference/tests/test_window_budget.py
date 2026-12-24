"""Backward-compatible window budget metadata on newly exported tokenizer assets."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from brainmu_tokenizer_v2 import load
from brainmu_tokenizer_v2.api import FULL_WINDOW_ASSETS, Tokenizer
from brainmu_tokenizer_v2._vendor._shim import file_sha
from brainmu_tokenizer_v2._vendor.modeling.unitok.encoding_contract import ASSET_CONTRACT
from brainmu_tokenizer_v2._vendor.data.registry import registry
from brainmu_tokenizer_v2.preprocess import full_window_tokens


def tokenizer(tmp_path, *, asset_hash, species="human", budget=None, weight_state="ema"):
    entries = {entry.key: entry for entry in registry().of_species(species)}
    spec = {"species": species, "weight_state": weight_state}
    if budget is not None:
        spec["window_token_budget"] = budget
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "encoding_spec.json").write_text(json.dumps(spec))
    (tmp_path / "COMPLETE.json").write_text(json.dumps({"sha256": asset_hash}))
    return Tokenizer(SimpleNamespace(entries=entries), tmp_path)


def test_known_asset_without_metadata_keeps_full_window_budgets(tmp_path):
    tok = tokenizer(tmp_path, asset_hash=next(iter(FULL_WINDOW_ASSETS)))
    assert tok.window_token_budget is None
    assert tok.window_tokens("human/eeg") == 15360
    assert tok.window_tokens("human/ieeg") == 15360
    assert tok.window_tokens("human/meg") == 14400
    assert tok.window_tokens("human/fnirs") == 640


@pytest.mark.parametrize("weight_state", ["ema", "model"])
def test_new_asset_metadata_selects_budget_independently_of_hash(tmp_path, weight_state):
    known_hash = next(iter(FULL_WINDOW_ASSETS))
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
        budgets = {key: registry()[key].max_tokens for key in keys}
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
    ({"human/eeg": full_window_tokens(registry()["human/eeg"]) + 1}, "integer in 2560\\.\\.15360"),
])
def test_malformed_window_budget_is_rejected(tmp_path, budget, message):
    with pytest.raises(ValueError, match=message):
        tokenizer(tmp_path, asset_hash="3" * 64, budget=budget)


def test_empty_map_uses_registry_budgets_everywhere(tmp_path):
    tok = tokenizer(tmp_path, asset_hash=next(iter(FULL_WINDOW_ASSETS)), budget={})
    assert tok.window_token_budget == {}
    for key in ("human/eeg", "human/ieeg", "human/meg", "human/fnirs"):
        assert tok.window_tokens(key) == registry()[key].max_tokens


def test_new_field_remains_covered_by_exact_asset_checksums(tmp_path):
    spec = {"species": "human", "encoding": {}, "window_token_budget": {"human/eeg": 2560}}
    (tmp_path / "encoding_spec.json").write_text(json.dumps(spec))
    (tmp_path / "ema.safetensors").write_bytes(b"not used before the checksum gate")
    complete = {"contract": ASSET_CONTRACT, "sha256": "0" * 64,
                "encoding_spec_sha256": "0" * 64}
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="encoding identity mismatch"):
        load(tmp_path)

    complete["encoding_spec_sha256"] = file_sha(tmp_path / "encoding_spec.json")
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="content identity mismatch"):
        load(tmp_path)
