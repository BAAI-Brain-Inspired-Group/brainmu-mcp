"""Local checkpoint formats and structured installation checks for BrainToken."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_model

from .. import _braintoken as bt
from .._braintoken import loading, selftest

ASSET_CONTRACT = "tokenizer_asset_v11"
V8_CONTRACT = "tokenizer_asset_v8"
LEGACY_FILES = ("COMPLETE.json", "encoding_spec.json", "ema.safetensors")

# Canonical encoding blocks exported by the earlier inference library.
# These pin geometry and normalization independently of the step and weight digest.
_ENCODING_SHA256 = {
    "human": "1c56cb8d76fc2a1bbf86b94e543c3cbf18f3ccaf9918266d7269e18437f6858d",
    "monkey": "b78a008ab3d759d1929c2385e121fc123235fb4f75190f4211a58b5c82c51cc7",
    "mouse": "1bbfd53999810a70e55f4f15eecd2d13e50c2badcf38cf23832cfb07584cfbed",
    "behavior": "7db6994f1a71ee99c22941df90192d0cdf491dc7eb884fd7643b0558dc5a4d2a",
}

_V8_ENCODING_SHA256 = {
    "human": "5124aa99204b1a246cc8712be31fb5c9c70b505b5b13c4e2eca95041cb59ffb9",
    "monkey": "28210b38e8da0e4c8dc13fcc3ffcf3e359c99a03c94931235602bedf0713ba50",
    "mouse": "d0625660e3dc9ddf5237b0fbd606e5793a1d4798f05a01fc56ad771ca6b02fae",
    "behavior": "ac195f942dc4640ef36e9b203130ab24d2e8db2b4f1923e06abab2d52d6ab964",
}

# Only these five entries had training limits below the full canvas.
LEGACY_LIMITS = {
    "human/eeg": 2560, "human/ieeg": 2560, "human/meg": 3840,
    "monkey/eeg": 2560, "monkey/ieeg": 2560,
}


def public_checkpoint(root: Path) -> tuple[str, str] | None:
    """Check a possibly partial download without opening any weight file."""
    path = root / "config.json"
    if not path.exists() and not (root / "model.safetensors").exists():
        return None
    if any((root / name).exists() for name in LEGACY_FILES):
        raise ValueError(f"Mixed BrainToken and legacy tokenizer files in {root}. Use separate directories.")
    config = json.loads(path.read_text(encoding="utf-8"))
    route = config.get("tokenizer") if isinstance(config, dict) else None
    if route not in bt.CHECKPOINTS or config != loading.checkpoint_config(route):
        raise ValueError(f"Expected an unmodified BrainToken 1221 configuration in {path}")
    return route, config["weights"]["sha256"]


class LegacyTokenizer(bt.Tokenizer):
    """Apply training limits recorded by earlier exporters to the official tokenizer."""

    def __init__(self, model, directory, config, spec):
        super().__init__(model, directory, config)
        self.step = spec.get("step")
        budget = spec.get("window_token_budget")
        self.window_token_budget = budget
        if "window_token_budget" not in spec:
            return
        if not isinstance(budget, dict):
            raise ValueError("encoding_spec.window_token_budget must be an object")
        for key, value in budget.items():
            if key not in model.entries:
                raise ValueError(f"window_token_budget names unknown entry {key!r}")
            entry = self.entry(key)
            if entry.layout != "grid_2d" or key == "behavior/continuous":
                raise ValueError(f"window_token_budget does not apply to entry {key!r}")
            minimum = LEGACY_LIMITS.get(key, entry.max_tokens)
            if type(value) is not int or not minimum <= value <= entry.max_tokens:
                raise ValueError(f"window_token_budget[{key!r}] must be an integer in {minimum}..{entry.max_tokens}")

    def window_tokens(self, key: str) -> int:
        full = self.entry(key).max_tokens
        limit = LEGACY_LIMITS.get(key, full)
        if self.window_token_budget is not None:
            return self.window_token_budget.get(key, limit)
        if self.sha256 == loading.checkpoint_config(self.species)["weights"]["sha256"]:
            return full
        return limit

    def prepare(self, key, *args, **kwargs):
        if key in LEGACY_LIMITS:
            kwargs["max_tokens"] = self.window_tokens(key)
        return super().prepare(key, *args, **kwargs)


def _legacy_config(path: Path) -> tuple[dict, dict]:
    complete = json.loads((path / "COMPLETE.json").read_text(encoding="utf-8"))
    raw = (path / "encoding_spec.json").read_bytes()
    spec_digest = hashlib.sha256(raw).hexdigest()
    contract = complete.get("contract")
    if contract not in (ASSET_CONTRACT, V8_CONTRACT) or spec_digest != complete.get("encoding_spec_sha256"):
        raise ValueError("Tokenizer asset encoding identity mismatch. Expected a verified v8 or v11 export.")
    if loading._sha256(path / "ema.safetensors") != complete.get("sha256"):
        raise ValueError("Tokenizer asset content identity mismatch")
    spec = json.loads(raw)
    route = spec["species"]
    encoding = json.dumps(spec["encoding"], sort_keys=True, separators=(",", ":")).encode()
    expected = _V8_ENCODING_SHA256 if contract == V8_CONTRACT else _ENCODING_SHA256
    if hashlib.sha256(encoding).hexdigest() != expected.get(route):
        raise ValueError(f"Incompatible {contract.split('_')[-1]} encoding for {route}")
    config = loading.checkpoint_config(route)
    weights = dict(config["weights"], file="ema.safetensors", sha256=complete["sha256"], state=spec["weight_state"])
    return dict(config, weights=weights, contract=contract), spec


def _v8_network(route: str, path: Path, device):
    """V8 checkpoints predate query/key normalization and residual layer scaling."""
    with torch.device(device):
        model = loading.BrainTokenModel(route)
        for block in (*model.shared_encoder_blocks, *model.shared_decoder_blocks):
            block.attn.q_norm = torch.nn.Identity()
            block.attn.k_norm = torch.nn.Identity()
            block.ls1 = torch.nn.Identity()
            block.ls2 = torch.nn.Identity()
    load_model(model, str(path), strict=True, device=str(device))
    return model.eval()


def load(path: Path, *, device="cpu") -> bt.Tokenizer:
    """Read both layouts in place. Verify the header before constructing the network."""
    public = public_checkpoint(path)
    if public is None:
        config, spec = _legacy_config(path)
    else:
        config = loading._validate(path, public[0])
    weights = config["weights"]
    contract = config.get("contract", ASSET_CONTRACT)
    with safe_open(path / weights["file"], framework="pt", device="cpu") as archive:
        meta = archive.metadata() or {}
        if meta.get("contract") != contract or meta.get("weight_state") != weights["state"]:
            raise ValueError("BrainToken weights metadata mismatch")
        if any(archive.get_slice(key).get_dtype() != "F32" for key in archive.keys()):
            raise ValueError("BrainToken requires FP32 checkpoint tensors")
    if contract == V8_CONTRACT:
        model = _v8_network(config["tokenizer"], path / weights["file"], device)
    else:
        model = loading._network(config, path, torch.device(device))
    if public is None:
        return LegacyTokenizer(model, path, config, spec)
    return bt.Tokenizer(model, path, config)


def check_reference(tokenizer: bt.Tokenizer) -> dict:
    """Report ID agreement rather than printing the upstream CLI's summary."""
    route = tokenizer.species
    key, args = next((k, v) for k, v in selftest.reference_inputs().items() if k in tokenizer.entries)
    [window] = tokenizer.prepare(key, **args)
    [tokens] = tokenizer.encode(window)
    ids = tokens.ids.cpu().numpy()
    path = files(bt).joinpath("configs", "reference.npz")
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        expected = data[route + "_ids"]
        return dict(
            entry=key,
            asset_sha256_matches=tokenizer.sha256 == loading.checkpoint_config(route)["weights"]["sha256"],
            canvas_identical=selftest._canvas_hash(window) == str(data[route + "_canvas"]),
            n_tokens=int(ids.shape[0]),
            id_agreement=float((ids == expected).mean()) if expected.shape == ids.shape else 0.0,
        )
