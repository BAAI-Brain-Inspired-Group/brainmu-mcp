"""Resolve local or Hub checkpoints and validate weights before allocating GPU memory."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from ._model.network import BrainTokenModel
from .api import Tokenizer
from .registry import CHECKPOINTS, checkpoint_config

REPO_IDS = MappingProxyType({name: f"baai-brain/braintoken-1221-{name}" for name in CHECKPOINTS})


def _resolve(
    source: str | Path, revision: str | None, cache_dir: str | Path | None, local_files_only: bool
) -> tuple[Path, str | None]:
    if not isinstance(source, str) or source not in CHECKPOINTS:
        path = Path(source).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(
                f"No checkpoint directory at {path}. Pass a directory or one of {CHECKPOINTS}."
            )
        if revision is not None:
            raise ValueError("A Hub revision cannot be applied to a local directory")
        return path, None

    local = os.environ.get("BRAINTOKEN_WEIGHTS")
    if local:
        if revision is not None:
            raise ValueError("Unset BRAINTOKEN_WEIGHTS to load a specific Hub revision")
        return Path(local).expanduser() / source, source

    snapshot = snapshot_download(
        repo_id=REPO_IDS[source],
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_patterns=["config.json", "model.safetensors"],
    )
    return Path(snapshot), source


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate(directory: Path, expected: str | None) -> dict:
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing {config_path}. Download the complete checkpoint directory."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("tokenizer") not in CHECKPOINTS:
        raise ValueError(f"Invalid BrainToken configuration in {config_path}")
    name = config["tokenizer"]
    if expected is not None and name != expected:
        raise ValueError(f"Requested {expected!r}, but the directory contains {name!r}")
    reference = checkpoint_config(name)
    if config != reference:
        raise ValueError(
            f"Incompatible {name} configuration. Check the library and weights versions."
        )
    path = directory / reference["weights"]["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download both config.json and model.safetensors.")
    if _sha256(path) != reference["weights"]["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path}. Download the checkpoint again.")
    return reference


def _network(config: dict, directory: Path, device: torch.device) -> BrainTokenModel:
    # Construct shapes only. Materialize parameters directly from the verified file.
    with torch.device("meta"):
        model = BrainTokenModel(config["tokenizer"])
    path = directory / config["weights"]["file"]
    with safe_open(path, framework="pt", device="cpu") as archive:
        metadata = archive.metadata() or {}
        if metadata.get("weight_state") != config["weights"]["state"]:
            raise ValueError("Checkpoint metadata does not match the configuration")
        tensors = {key: archive.get_tensor(key) for key in archive.keys()}
        if any(t.dtype != torch.float32 for t in tensors.values()):
            raise ValueError("BrainToken requires FP32 checkpoint tensors")

        # Safetensors stores each shared parameter once. Restore only aliases
        # that refer to the same parameter in the constructed architecture.
        reference = model.state_dict(keep_vars=True)
        for key in reference.keys() - tensors.keys():
            alias = metadata.get(key)
            if alias not in tensors or reference[key] is not reference.get(alias):
                raise ValueError(f"Missing shared weight {key!r}")
            tensors[key] = tensors[alias]

        model.load_state_dict(tensors, assign=True, strict=True)
    return model.to(device).eval()


def load(
    source: str | Path,
    *,
    device: str | torch.device = "cpu",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Tokenizer:
    """Load one pretrained tokenizer by name or checkpoint directory.

    Use ``"human"``, ``"monkey"``, ``"mouse"`` or ``"behavior"`` to download a
    single checkpoint from Hugging Face. Set BRAINTOKEN_WEIGHTS to a local
    directory containing those subdirectories to work offline. A direct path
    always takes precedence and must contain config.json and model.safetensors.

    The default device is CPU. Pass ``device="auto"`` to select CUDA when available.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("BrainToken supports CPU and CUDA devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use device='cpu' or install a CUDA build of PyTorch."
        )
    directory, expected = _resolve(source, revision, cache_dir, local_files_only)
    config = _validate(directory, expected)
    model = _network(config, directory, device)
    return Tokenizer(model, directory, config)
