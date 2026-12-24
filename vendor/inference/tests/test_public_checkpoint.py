"""Exercise the public loader offline with one real safetensors parameter."""
import hashlib
import json

import pytest
import torch
from brainmu_tokenizer_v2 import checkpoints, load, public_checkpoint
from brainmu_tokenizer_v2._vendor.modeling.unitok.encoding_contract import (
    ASSET_CONTRACT,
    encoding_spec,
)
from safetensors.torch import save_file


def checkpoint(root, monkeypatch, *, state="ema", contract=ASSET_CONTRACT, dtype=torch.float32):
    path = root / "model.safetensors"
    save_file({"weight": torch.ones(1, dtype=dtype)}, path,
              metadata={"contract": contract, "weight_state": state})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config = {"tokenizer": "human", "weights": {"sha256": digest}}
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setitem(checkpoints._CONFIG_SHA256, "human", hashlib.sha256(canonical).hexdigest())
    (root / "config.json").write_text(json.dumps(config, indent=4))
    return digest


class TinyModel(torch.nn.Module):
    entries = {}

    def __init__(self, route, **kwargs):
        super().__init__()
        self.route = route
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def encoding_spec(self):
        return encoding_spec(self.route)


def test_read_only_public_load(tmp_path, monkeypatch):
    digest = checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(checkpoints, "Tokenizer", TinyModel)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert public_checkpoint(tmp_path) == ("human", digest)
    tok = load(tmp_path, device=torch.device("cpu"))
    assert (tok.species, tok.sha256, tok.weight_state, tok.step) == ("human", digest, "ema", None)
    assert tok.model.weight.item() == 1 and not tok.model.training
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_config_discovery_does_not_load_weights(tmp_path, monkeypatch):
    assert public_checkpoint(tmp_path) is None
    digest = checkpoint(tmp_path, monkeypatch)
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    assert public_checkpoint(tmp_path) == ("human", digest)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(tmp_path)
    config = {"tokenizer": "human", "weights": {"sha256": hashlib.sha256(b"changed").hexdigest()}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="BrainToken 1221"):
        load(tmp_path)


@pytest.mark.parametrize("name", ["COMPLETE.json", "encoding_spec.json", "ema.safetensors"])
def test_reject_mixed_formats(tmp_path, monkeypatch, name):
    checkpoint(tmp_path, monkeypatch)
    (tmp_path / name).touch()
    with pytest.raises(ValueError, match="Mixed"):
        load(tmp_path)


@pytest.mark.parametrize("changes, error", [
    ({"state": "model"}, "metadata"),
    ({"contract": "old"}, "metadata"),
    ({"dtype": torch.float16}, "FP32"),
])
def test_header_checks_precede_model_allocation(tmp_path, monkeypatch, changes, error):
    checkpoint(tmp_path, monkeypatch, **changes)
    monkeypatch.setattr(checkpoints, "Tokenizer", lambda *a, **kw: pytest.fail("allocated model"))
    with pytest.raises(ValueError, match=error):
        load(tmp_path)
