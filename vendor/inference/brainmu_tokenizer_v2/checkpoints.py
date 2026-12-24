"""Read the public BrainToken 1221 release with the vendored v11 model."""
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_model

from ._vendor._shim import file_sha
from ._vendor.modeling.unitok.asset import Tokenizer
from ._vendor.modeling.unitok.encoding_contract import (
    ASSET_CONTRACT,
    validate_encoding_spec,
)
from ._vendor.modeling.unitok.slot_policy import (
    architecture_block_kwargs,
    architecture_spec,
)

# Canonical config.json from baai-brain/braintoken-1221-{route}. Each config
# pins the complete input geometry, architecture and model.safetensors SHA-256.
_CONFIG_SHA256 = {
    "human": "0a297f4e8120ed743a2afc0194fdae0b5d5dccb51a15abad93d9d0b8712d1831",
    "monkey": "9cd8b9d4cd48173f0c44978541466917a7fe7a6aa385a0e31dcdf8e53e8f45b8",
    "mouse": "3642715a9ded1b02e025e44df91d9a46422749b9c8dcdfc4ef74ea37b19c8555",
    "behavior": "669aae5cb30d8055857bae8905eb177125b8154266143b16aee0dc4953d52cd0",
}


def public_checkpoint(directory: str | Path) -> tuple[str, str] | None:
    """Return the public route and expected weight SHA-256 without reading weights.

    Return None for a legacy directory. Reject mixed formats even if one is incomplete.
    """
    root = Path(directory)
    path = root / "config.json"
    if not path.exists() and not (root / "model.safetensors").exists():
        return None
    if any((root / name).exists() for name in ("COMPLETE.json", "encoding_spec.json", "ema.safetensors")):
        raise ValueError(f"Mixed BrainToken and legacy tokenizer files in {root}. Use separate directories.")
    config = json.loads(path.read_text(encoding="utf-8"))
    route = config.get("tokenizer") if isinstance(config, dict) else None
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    if not isinstance(route, str) or hashlib.sha256(canonical).hexdigest() != _CONFIG_SHA256.get(route):
        raise ValueError(f"Expected an unmodified BrainToken 1221 configuration in {path}")
    return route, config["weights"]["sha256"]


def load_public_model(root: Path, route: str, sha256: str, *, device):
    """The four verified releases share the v11 architecture and EMA weights."""
    path = root / "model.safetensors"
    if file_sha(path) != sha256:
        raise ValueError(f"BrainToken weights SHA-256 mismatch for {path}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("contract") != ASSET_CONTRACT or metadata.get("weight_state") != "ema":
            raise ValueError(f"BrainToken weights metadata mismatch for {path}")
        if any(handle.get_slice(key).get_dtype() != "F32" for key in handle.keys()):
            raise ValueError(f"Expected FP32 BrainToken weights in {path}")

    architecture = architecture_spec(route)
    model = Tokenizer(route, grad_checkpointing=False, architecture=architecture,
                      **architecture_block_kwargs(architecture))
    validate_encoding_spec(model.encoding_spec(), species=route, contract=ASSET_CONTRACT)
    model = model.to(device).eval()
    load_model(model, str(path), strict=True, device=str(device))
    return model
