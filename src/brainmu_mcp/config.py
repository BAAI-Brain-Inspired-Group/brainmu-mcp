from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


def _detect_project_root() -> Path:
    env_root = os.environ.get("BRAINMU_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    candidates: list[Path] = []
    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    prefix = Path(sys.prefix).resolve()
    candidates.append(prefix)
    candidates.extend(prefix.parents)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "configs" / "default_assets.toml").is_file() or (cand / "assets" / "weights").is_dir():
            return cand
    return here.parents[2]


PACKAGE_ROOT = _detect_project_root()
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default_assets.toml"


@dataclass
class RuntimeConfig:
    project_root: Path
    weights_dir: Path
    siglip_gpu_dir: Path
    siglip_light_dir: Path
    siglip_fallback_hf: str
    device_Preference: str
    min_free_vram_gb: float
    max_resident_routes: int
    cpu_threads: int

    @classmethod
    def load(cls, config_path: Path | str | None = None) -> "RuntimeConfig":
        cfg_file = Path(config_path or os.environ.get("BRAINMU_MCP_CONFIG") or DEFAULT_CONFIG_PATH)
        raw: dict = {}
        if cfg_file.is_file():
            raw = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        rt = raw.get("runtime", {})
        assets = raw.get("assets", {})

        def _resolve(env_key: str, default_rel: str, alternate: str = "") -> Path:
            val = os.environ.get(env_key) or (alternate and os.environ.get(alternate))
            if val:
                return Path(val).expanduser().resolve()
            p = Path(default_rel).expanduser()
            return p if p.is_absolute() else (PACKAGE_ROOT / p)

        # Keep an existing checkout usable, including offline and read-only installations.
        local = PACKAGE_ROOT / "assets/weights"
        default_weights = local if local.is_dir() else Path.home() / ".cache/braintoken/weights"
        return cls(
            project_root=PACKAGE_ROOT,
            weights_dir=_resolve(
                "BRAINMU_WEIGHTS_DIR", assets.get("weights_dir", str(default_weights)), "BRAINTOKEN_WEIGHTS"
            ),
            siglip_gpu_dir=_resolve(
                "BRAINMU_SIGLIP_DIR", assets.get("siglip_gpu_dir", "assets/siglip/ViT-SO400M-16-SigLIP2-256")
            ),
            siglip_light_dir=_resolve(
                "BRAINMU_SIGLIP_LIGHT_DIR", assets.get("siglip_light_dir", "assets/siglip/ViT-L-16-SigLIP2-256")
            ),
            siglip_fallback_hf=os.environ.get(
                "BRAINMU_SIGLIP_FALLBACK_HF", assets.get("siglip_fallback_hf", "hf-hub:timm/ViT-B-16-SigLIP2-256")
            ),
            device_Preference=os.environ.get("BRAINMU_DEVICE", rt.get("device", "auto")),
            min_free_vram_gb=float(os.environ.get("BRAINMU_MIN_FREE_VRAM_GB", rt.get("min_free_vram_gb", 12.0))),
            max_resident_routes=int(os.environ.get("BRAINMU_MAX_RESIDENT_ROUTES", rt.get("max_resident_routes", 4))),
            cpu_threads=int(os.environ.get("BRAINMU_CPU_THREADS", rt.get("cpu_threads", 16))),
        )

    def resolve_device(self) -> tuple[str, dict]:
        """Select execution device safely without disturbing full-VRAM training jobs on shared nodes."""
        import torch

        pref = self.device_Preference.strip().lower()
        if pref != "auto":
            return pref, {"policy": "explicit", "selected": pref}

        if not torch.cuda.is_available():
            return "cpu", {"policy": "auto", "selected": "cpu", "reason": "CUDA not available"}

        gpu_candidates: list[tuple[float, int, float]] = []
        per_gpu = []
        for idx in range(torch.cuda.device_count()):
            try:
                free_b, total_b = torch.cuda.mem_get_info(idx)
                free_gb = free_b / (1024**3)
                total_gb = total_b / (1024**3)
                per_gpu.append({"gpu": idx, "name": torch.cuda.get_device_name(idx), "free_gb": round(free_gb, 2), "total_gb": round(total_gb, 2)})
                if free_gb >= self.min_free_vram_gb:
                    gpu_candidates.append((free_gb, idx, total_gb))
            except Exception as exc:
                per_gpu.append({"gpu": idx, "error": str(exc)})

        if gpu_candidates:
            gpu_candidates.sort(reverse=True)
            best_free, best_idx, best_total = gpu_candidates[0]
            sel = f"cuda:{best_idx}"
            return sel, {
                "policy": "auto",
                "selected": sel,
                "free_gb": round(best_free, 2),
                "total_gb": round(best_total, 2),
                "min_free_vram_gb": self.min_free_vram_gb,
            }

        return "cpu", {
            "policy": "auto",
            "selected": "cpu",
            "reason": f"No visible GPU currently has >= {self.min_free_vram_gb:.1f} GB free VRAM; safely using CPU",
            "visible_gpus": per_gpu,
        }
