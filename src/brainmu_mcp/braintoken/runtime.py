from __future__ import annotations

import gc
import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import brainmu_tokenizer_v2 as bt
import torch

from ..config import RuntimeConfig

# The 1221 configurations also pin the corresponding model digests.
RELEASES = {
    "human": ("bf352541ea64cc6bea1a323cc9f589578d492178", 3139112392),
    "monkey": ("8c6aadd1e9ddb86b61659231974564d1b473b95a", 3133965244),
    "mouse": ("774aae5f51c1f7d4f79c1bac004387fbacd7085e", 2868834640),
    "behavior": ("1b89d5dc38c3448850609c668ed866142ffe9302", 2601198148),
}
ROUTES = tuple(RELEASES)


@dataclass
class LoadedSiglip:
    variant: str
    source: str
    device: str
    embed_dim: int
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    model: Any
    tokenizer: Any
    context_length: int


class ModelRuntime:
    """Thread-safe resident model manager for brainµ routes and companion SigLIP2."""

    def __init__(self, config: RuntimeConfig | None = None):
        self.config = config or RuntimeConfig.load()
        self._lock = threading.RLock()
        self._download_lock = threading.Lock()
        self._device, self._device_info = self.config.resolve_device()
        self._routes: OrderedDict[str, bt.Tokenizer] = OrderedDict()
        self._route_load_sec: dict[str, float] = {}
        self._siglip: LoadedSiglip | None = None

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def device(self) -> str:
        return self._device

    @staticmethod
    def _checkpoint(path: Path, route: str) -> dict[str, Any]:
        """Read metadata only. The tokenizer verifies the actual bytes at load time."""
        public = bt.public_checkpoint(path)
        if public is not None:
            species, sha = public
            filename = "model.safetensors"
            meta = dict(format="braintoken-1221", sha256=sha, weight_state="ema", step=None)
        else:
            filename = "ema.safetensors"
            complete = json.loads((path / "COMPLETE.json").read_text(encoding="utf-8"))
            spec = json.loads((path / "encoding_spec.json").read_text(encoding="utf-8"))
            species = spec["species"]
            meta = dict(format="formal", sha256=complete["sha256"], weight_state=spec["weight_state"],
                        step=spec.get("step"))
        if species != route:
            raise ValueError(f"Expected {route} weights at {path}, found {species}.")
        if not (path / filename).is_file():
            raise FileNotFoundError(f"Missing {path / filename}.")
        return meta

    def available_routes(self) -> dict[str, dict[str, Any]]:
        info = {}
        for route in ROUTES:
            path = self.config.weights_dir / route
            item = dict(present=False, path=str(path), loaded=route in self._routes,
                        repository=f"baai-brain/braintoken-1221-{route}", download_bytes=RELEASES[route][1])
            if path.is_dir():
                try:
                    item.update(self._checkpoint(path, route), present=True, load_seconds=self._route_load_sec.get(route))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    item["error"] = str(exc)
            info[route] = item
        return info

    def download_weights(self, route: str) -> dict[str, Any]:
        """Verify an installed route or fetch the two public files, without allocating a model."""
        if route not in RELEASES:
            raise ValueError(f"Choose one of {ROUTES}.")
        revision, size = RELEASES[route]
        path = self.config.weights_dir / route
        repo = f"baai-brain/braintoken-1221-{route}"
        # Network I/O and file verification do not touch the resident model cache.
        with self._download_lock:
            config = path / "config.json"
            model = path / "model.safetensors"
            legacy = any((path / name).exists() for name in ("ema.safetensors", "COMPLETE.json", "encoding_spec.json"))
            reused = legacy or (config.is_file() and model.is_file())
            if not reused:
                from huggingface_hub import hf_hub_download

                if path.is_symlink() or config.is_symlink() or model.is_symlink():
                    raise ValueError(f"Choose a writable directory without incomplete symlinks for {route}.")
                for file in (config, model):
                    if not file.exists():
                        try:
                            hf_hub_download(repo, file.name, revision=revision, local_dir=path, token=False)
                        except Exception as exc:
                            raise ValueError(f"Could not fetch {repo}/{file.name} ({type(exc).__name__}). "
                                             f"Check Hub connectivity, offline mode and space for {size} bytes "
                                             f"at {path}. Retry this route. An interrupted file may restart from zero.") from None
                    if file == config and bt.public_checkpoint(path)[0] != route:
                        raise ValueError(f"Wrong BrainToken configuration at {path}.")
            meta = self._checkpoint(path, route)
            file = path / "ema.safetensors" if legacy else model
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != meta["sha256"]:
                raise ValueError(f"Weight SHA-256 mismatch at {file}. Move the damaged file aside and retry.")
            return dict(status="ok", route=route, path=str(path), reused=reused, verified=True,
                        size_bytes=file.stat().st_size, **meta)

    def get_tokenizer(self, entry_or_route: str, route_override: str | None = None) -> bt.Tokenizer:
        route = entry_or_route.split("/")[0]
        if route not in ROUTES:
            raise ValueError(f"Unknown tokenizer route {route!r}. Choose from {ROUTES}.")
        with self._lock:
            rpath = Path(route_override).expanduser().resolve() if route_override else self.config.weights_dir / route
            cache_key = str(rpath) if route_override else route
            if cache_key in self._routes:
                tok = self._routes[cache_key]
                if tok.species != route:
                    raise ValueError(f"Expected {route} weights at {rpath}, found {tok.species}.")
                self._routes.move_to_end(cache_key)
                return tok

            if not rpath.is_dir():
                raise FileNotFoundError(
                    f"Tokenizer weights not found at {rpath}. Use download_braintoken_weights(route='{route}') "
                    f"for the configured directory or point route_override at a complete model."
                )
            self._checkpoint(rpath, route)

            while len(self._routes) >= max(1, self.config.max_resident_routes):
                _, evicted = self._routes.popitem(last=False)
                del evicted
                gc.collect()
                if self._device.startswith("cuda"):
                    torch.cuda.empty_cache()

            t0 = time.time()
            tok = bt.load(rpath, device=self._device)
            self._routes[cache_key] = tok
            self._route_load_sec[cache_key] = round(time.time() - t0, 2)
            return tok

    def _siglip_source(self, variant: str) -> tuple[str, Path | None]:
        local = {
            "so400m": ("ViT-SO400M-16-SigLIP2-256", self.config.siglip_gpu_dir),
            "large": ("ViT-L-16-SigLIP2-256", self.config.siglip_light_dir),
        }
        if variant.startswith("hf-hub:") and variant[7:].strip():
            return variant, None
        if variant == "auto":
            order = ("so400m", "large") if self._device.startswith("cuda") else ("large", "so400m")
        elif variant in local:
            order = (variant,)
        else:
            raise ValueError("Choose auto, so400m, large or an hf-hub: model ID.")
        for key in order:
            name, path = local[key]
            if (path / "open_clip_config.json").is_file() and (path / "open_clip_model.safetensors").is_file():
                return name, path
        if variant != "auto":
            raise FileNotFoundError(f"Missing open_clip_config.json or open_clip_model.safetensors in {local[variant][1]}.")
        return self.config.siglip_fallback_hf, None

    def get_siglip(self, variant: str = "auto") -> LoadedSiglip:
        with self._lock:
            chosen_name, chosen_dir = self._siglip_source(variant)
            source = str(chosen_dir) if chosen_dir else chosen_name
            if self._siglip is not None and self._siglip.source == source:
                return self._siglip

            import open_clip

            if chosen_dir is not None:
                from open_clip.factory import _MODEL_CONFIGS
                from safetensors.torch import load_file
                from transformers import AutoTokenizer

                cfg = json.loads((chosen_dir / "open_clip_config.json").read_text(encoding="utf-8"))
                model_cfg = cfg["model_cfg"]
                pre_cfg = cfg.get("preprocess_cfg", {})
                reg_name = f"brainmu_local_{chosen_name.lower().replace('-', '_')}"
                _MODEL_CONFIGS[reg_name] = model_cfg
                model = open_clip.create_model(reg_name, pretrained=None, device="cpu")
                sd = load_file(str(chosen_dir / "open_clip_model.safetensors"), device="cpu")
                model.load_state_dict(sd, strict=True)
                model.eval().to(self._device)
                hf_tok = AutoTokenizer.from_pretrained(str(chosen_dir), local_files_only=True)
                ctx_len = int(model_cfg.get("text_cfg", {}).get("context_length", 64))
                img_size = int(model_cfg.get("vision_cfg", {}).get("image_size", 256))
                embed_dim = int(model_cfg.get("embed_dim", 1024))
                mean = tuple(float(x) for x in pre_cfg.get("mean", [0.5, 0.5, 0.5]))
                std = tuple(float(x) for x in pre_cfg.get("std", [0.5, 0.5, 0.5]))
                self._siglip = LoadedSiglip(
                    variant=chosen_name,
                    source=str(chosen_dir),
                    device=self._device,
                    embed_dim=embed_dim,
                    image_size=img_size,
                    mean=mean,  # type: ignore[arg-type]
                    std=std,  # type: ignore[arg-type]
                    model=model,
                    tokenizer=hf_tok,
                    context_length=ctx_len,
                )
                return self._siglip

            hf_id = chosen_name
            model, _ = open_clip.create_model_from_pretrained(hf_id, device=self._device)
            model.eval()
            oc_tok = open_clip.get_tokenizer(hf_id)
            preprocess = open_clip.get_model_preprocess_cfg(model)
            size = preprocess.get("size", getattr(model.visual, "image_size", 256))
            if isinstance(size, (list, tuple)):
                if len(set(size)) != 1:
                    raise ValueError("Choose a model with square image inputs.")
                size = size[0]
            self._siglip = LoadedSiglip(
                variant=hf_id,
                source=hf_id,
                device=self._device,
                embed_dim=int(getattr(model.visual, "output_dim", getattr(model, "embed_dim", 768))),
                image_size=int(size),
                mean=tuple(preprocess.get("mean", (0.5, 0.5, 0.5))),
                std=tuple(preprocess.get("std", (0.5, 0.5, 0.5))),
                model=model,
                tokenizer=oc_tok,
                context_length=int(getattr(model, "context_length", 64)),
            )
            return self._siglip

    def status(self, run_selftest: bool = False, selftest_routes: list[str] | None = None) -> dict[str, Any]:
        siglip_available = {
            "ViT-SO400M-16-SigLIP2-256": (self.config.siglip_gpu_dir / "open_clip_model.safetensors").is_file(),
            "ViT-L-16-SigLIP2-256": (self.config.siglip_light_dir / "open_clip_model.safetensors").is_file(),
            "loaded_variant": self._siglip.variant if self._siglip else None,
        }
        out: dict[str, Any] = {
            "tokenizer_library_version": bt.__version__,
            "device": self._device,
            "device_selection": self._device_info,
            "weights_dir": str(self.config.weights_dir),
            "routes": self.available_routes(),
            "siglip": siglip_available,
        }
        if run_selftest:
            from brainmu_tokenizer_v2 import selftest

            with self._lock:
                present_routes = selftest_routes or [r for r, meta in out["routes"].items() if meta["present"]]
                for route in present_routes:
                    meta = out["routes"].get(route)
                    if not meta or not meta["present"]:
                        detail = (meta or {}).get("error", f"Check {self.config.weights_dir} and route name.")
                        raise ValueError(f"Cannot test {route!r}. {detail}")
                out["selftest"] = (selftest.run(self.config.weights_dir, device=self._device, routes=present_routes)
                                   if present_routes else {})
        return out


_GLOBAL_RUNTIME: ModelRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime() -> ModelRuntime:
    global _GLOBAL_RUNTIME
    with _RUNTIME_LOCK:
        if _GLOBAL_RUNTIME is None:
            _GLOBAL_RUNTIME = ModelRuntime()
        return _GLOBAL_RUNTIME
