"""Load species YAML files, validate entries with brainmu_core.registry and build the global registry.

This package supplies entry values. brainmu_core/registry.py defines and validates the schema.
"""

from __future__ import annotations

import functools
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from brainmu_tokenizer_v2._vendor.brainmu_core.contracts import require, require_contract
from brainmu_tokenizer_v2._vendor.brainmu_core.registry import ModalityEntry, ModalityRegistry, SlotSpec, WindowNormSpec

REGISTRY_DIR = Path(__file__).resolve().parent
SPECIES_FILES = ("human.yaml", "monkey.yaml", "mouse.yaml", "behavior.yaml")

_TUPLE_FIELDS = (
    "canvas",
    "patch",
    "encoder_stem_stride",
    "rate_candidates",
    "supported_rate_hz",
    "mllm_rates",
    "position_capacity",
    "rope_base",
)


def _slot_from(obj: Mapping[str, Any]) -> SlotSpec:
    data = dict(obj)
    data["sensor_groups"] = tuple(data.get("sensor_groups") or ())
    data["forbid_augmentations"] = frozenset(data.get("forbid_augmentations") or ())
    return SlotSpec(**data)


_WINDOW_NORM_KEYS = frozenset(f.name for f in fields(WindowNormSpec))


def _window_norm_from(obj: Any, *, where: str) -> WindowNormSpec:
    """Parse a WindowNormSpec mapping. Reject missing policies, unknown keys and other input types."""
    require(isinstance(obj, Mapping), f"{where}: window_norm must be a mapping, got {type(obj).__name__}")
    unknown = sorted(set(obj) - _WINDOW_NORM_KEYS)
    require(not unknown, f"{where}: unknown window_norm keys {unknown} (allowed {sorted(_WINDOW_NORM_KEYS)})")
    require("policy" in obj, f"{where}: window_norm requires policy")
    return WindowNormSpec(**dict(obj))


def entry_from_yaml(species: str, modality: str, obj: Mapping[str, Any]) -> ModalityEntry:
    data = dict(obj)
    data.pop("notes", None)
    notes = str(obj.get("notes") or "").strip()
    for key in _TUPLE_FIELDS:
        if key in data and data[key] is not None:
            data[key] = tuple(data[key])
    if "encoder_stage_strides" in data:
        data["encoder_stage_strides"] = tuple(tuple(s) for s in data["encoder_stage_strides"])
    data["allowed_augmentations"] = frozenset(data.get("allowed_augmentations") or ())
    data["slots"] = tuple(_slot_from(s) for s in data.get("slots") or ())
    data["accepts_groups"] = dict(data.get("accepts_groups") or {})
    if data.get("window_norm") is not None:
        data["window_norm"] = _window_norm_from(data["window_norm"], where=f"{species}/{modality}")
    return ModalityEntry(species=species, modality=modality, notes=notes, **data)


def entries_from_file(path: Path) -> list[ModalityEntry]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    require_contract(doc, "brainmu_modality_registry_v1", where=str(path))
    species = doc["species"]
    defaults = dict(doc.get("defaults") or {})
    # Each entry must specify its own window normalization policy.
    require("window_norm" not in defaults, f"{path}: specify window_norm on each entry and omit it from defaults")
    out: list[ModalityEntry] = []
    for modality, raw in (doc.get("entries") or {}).items():
        merged = {**defaults, **dict(raw)}
        out.append(entry_from_yaml(species, modality, merged))
    return out


def load_registry(paths: Iterable[Path] | None = None) -> ModalityRegistry:
    files = list(paths) if paths is not None else [REGISTRY_DIR / n for n in SPECIES_FILES]
    entries: list[ModalityEntry] = []
    found = False
    for path in files:
        if not path.exists():
            continue
        found = True
        entries.extend(entries_from_file(path))
    require(found, f"Empty registry. None of these files exist: {[str(p) for p in files]}")
    return ModalityRegistry.from_entries(entries)


@functools.lru_cache(maxsize=1)
def registry() -> ModalityRegistry:
    """Return the process-wide registry, validated on first load."""
    return load_registry()


def get(species: str, modality: str) -> ModalityEntry:
    return registry().get(species, modality)
