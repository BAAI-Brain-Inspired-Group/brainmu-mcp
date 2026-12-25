"""Exercise the public loader offline with one real safetensors parameter."""
import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from brainmu_mcp._braintoken import loading
from brainmu_mcp.braintoken import checkpoints
from brainmu_mcp.braintoken.checkpoints import ASSET_CONTRACT, load, public_checkpoint


def checkpoint(root, monkeypatch, *, state="ema", contract=ASSET_CONTRACT, dtype=torch.float32):
    path = root / "model.safetensors"
    save_file({"weight": torch.ones(1, dtype=dtype)}, path,
              metadata={"contract": contract, "weight_state": state})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config = loading.checkpoint_config("human")
    config["weights"]["sha256"] = digest
    monkeypatch.setattr(loading, "checkpoint_config", lambda route: config)
    (root / "config.json").write_text(json.dumps(config, indent=4))
    return digest


class TinyModel(torch.nn.Module):
    entries = {}

    def __init__(self, route, **kwargs):
        super().__init__()
        self.route = route
        self.weight = torch.nn.Parameter(torch.zeros(1))


def test_read_only_public_load(tmp_path, monkeypatch):
    digest = checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(loading, "BrainTokenModel", TinyModel)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert public_checkpoint(tmp_path) == ("human", digest)
    tok = load(tmp_path, device=torch.device("cpu"))
    assert (tok.species, tok.sha256, tok.weight_state, getattr(tok, "step", None)) == ("human", digest, "ema", None)
    assert tok.model.weight.item() == 1 and not tok.model.training
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_config_discovery_does_not_load_weights(tmp_path, monkeypatch):
    assert public_checkpoint(tmp_path) is None
    digest = checkpoint(tmp_path, monkeypatch)
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    assert public_checkpoint(tmp_path) == ("human", digest)
    with pytest.raises(ValueError, match="SHA-?256 mismatch"):
        load(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["weights"]["sha256"] = hashlib.sha256(b"changed").hexdigest()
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
    monkeypatch.setattr(loading, "BrainTokenModel", lambda *a, **kw: pytest.fail("allocated model"))
    with pytest.raises(ValueError, match=error):
        load(tmp_path)


def test_legacy_export_uses_same_network_and_checks_encoding(tmp_path, monkeypatch):
    """The old container adds training metadata, but the parameter bytes are identical."""
    monkeypatch.setattr(loading, "BrainTokenModel", TinyModel)
    digest = checkpoint(tmp_path, monkeypatch)
    public = load(tmp_path)
    (tmp_path / "config.json").unlink()
    (tmp_path / "model.safetensors").rename(tmp_path / "ema.safetensors")
    spec = {"species": "human", "step": 4000, "weight_state": "ema", "encoding": {}}
    raw = json.dumps(spec).encode()
    (tmp_path / "encoding_spec.json").write_bytes(raw)
    complete = {"contract": ASSET_CONTRACT, "sha256": digest, "encoding_spec_sha256": hashlib.sha256(raw).hexdigest()}
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="Incompatible v11 encoding"):
        load(tmp_path)
    monkeypatch.setitem(checkpoints._ENCODING_SHA256, "human", hashlib.sha256(b"{}").hexdigest())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    legacy = load(tmp_path)
    assert (legacy.species, legacy.sha256, legacy.weight_state, legacy.step) == ("human", digest, "ema", 4000)
    assert torch.equal(legacy.model.weight, public.model.weight)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_v8_uses_unscaled_residuals_and_unnormalized_queries_and_keys(tmp_path, monkeypatch):
    class V8Stub(TinyModel):
        def __init__(self, route):
            super().__init__(route)
            self.shared_encoder_blocks = torch.nn.ModuleList([self.block()])
            self.shared_decoder_blocks = torch.nn.ModuleList([self.block()])

        @staticmethod
        def block():
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.q_norm = torch.nn.LayerNorm(1)
            block.attn.k_norm = torch.nn.LayerNorm(1)
            block.ls1 = torch.nn.Linear(1, 1)
            block.ls2 = torch.nn.Linear(1, 1)
            return block

    monkeypatch.setattr(loading, "BrainTokenModel", V8Stub)
    digest = checkpoint(tmp_path, monkeypatch, contract=checkpoints.V8_CONTRACT)
    (tmp_path / "config.json").unlink()
    (tmp_path / "model.safetensors").rename(tmp_path / "ema.safetensors")
    spec = {"species": "human", "weight_state": "ema", "encoding": {}}
    raw = json.dumps(spec).encode()
    (tmp_path / "encoding_spec.json").write_bytes(raw)
    complete = dict(contract=checkpoints.V8_CONTRACT, sha256=digest, encoding_spec_sha256=hashlib.sha256(raw).hexdigest())
    (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    monkeypatch.setitem(checkpoints._V8_ENCODING_SHA256, "human", hashlib.sha256(b"{}").hexdigest())
    model = load(tmp_path).model
    for block in (*model.shared_encoder_blocks, *model.shared_decoder_blocks):
        for op in (block.attn.q_norm, block.attn.k_norm, block.ls1, block.ls2):
            assert isinstance(op, torch.nn.Identity)
