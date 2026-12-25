"""Input geometry, sensor groups and sampling rates for the released checkpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from math import prod
from types import MappingProxyType

CHECKPOINTS = ("human", "monkey", "mouse", "behavior")


def _read(name: str) -> dict:
    path = files(__package__).joinpath("configs", name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_config(name: str) -> dict:
    """Return the expected public configuration without downloading weights."""
    if name not in CHECKPOINTS:
        raise ValueError(f"Unknown checkpoint {name!r}. Choose from {', '.join(CHECKPOINTS)}.")
    return _read(name)


@dataclass(frozen=True)
class Slot:
    """A component at a sensor position, such as HbO in an fNIRS pair."""

    name: str
    sensor_groups: tuple[str, ...]
    resample: str
    normalize: str
    activation: str


@dataclass(frozen=True)
class Entry:
    """One supported input. The canvas excludes the leading component axis."""

    key: str
    layout: str
    canvas: tuple[int, ...]
    patch: tuple[int, ...]
    in_channels: int
    encoder_stem_stride: tuple[int, ...]
    encoder_stage_strides: tuple[tuple[int, ...], ...]
    shortcut_downsample: str
    detail_refiner: bool
    position_capacity: tuple[int, ...]
    rope_base: tuple[float, ...]
    accepts_groups: Mapping[str, str]
    resample: str
    normalize: str
    activation: str
    rate_candidates: tuple[float, ...]
    supported_rate_hz: tuple[float, ...] = ()
    representation: str | None = None
    stem_group: str | None = None
    slots: tuple[Slot, ...] = ()

    @property
    def species(self) -> str:
        return self.key.split("/")[0]

    @property
    def modality(self) -> str:
        return self.key.split("/")[1]

    @property
    def stem_key(self) -> str:
        return self.stem_group or self.modality

    @property
    def token_grid(self) -> tuple[int, ...]:
        return tuple(d // p for d, p in zip(self.canvas, self.patch, strict=True))

    @property
    def max_tokens(self) -> int:
        return prod(self.token_grid)

    def slot_spec(self, index: int) -> Slot:
        if not 0 <= index < self.in_channels:
            raise IndexError(f"{self.key} has {self.in_channels} components")
        if self.slots:
            return self.slots[index]
        return Slot(
            self.modality,
            tuple(self.accepts_groups),
            self.resample,
            self.normalize,
            self.activation,
        )


def _entry(key: str, data: dict) -> Entry:
    fields = dict(data)
    for name in (
        "canvas",
        "patch",
        "encoder_stem_stride",
        "position_capacity",
        "rope_base",
        "rate_candidates",
        "supported_rate_hz",
    ):
        fields[name] = tuple(fields.get(name, ()))
    fields["encoder_stage_strides"] = tuple(map(tuple, fields["encoder_stage_strides"]))
    fields["accepts_groups"] = MappingProxyType(fields["accepts_groups"])
    fields["slots"] = tuple(
        Slot(**{**slot, "sensor_groups": tuple(slot["sensor_groups"])})
        for slot in fields.get("slots", ())
    )
    entry = Entry(key, **fields)
    if (len(entry.slots) or 1) != entry.in_channels:
        raise ValueError(f"Component count does not match {key}")
    if any(n % p for n, p in zip(entry.canvas, entry.patch, strict=True)):
        raise ValueError(f"Incomplete patch in the {key} canvas")
    return entry


@lru_cache(maxsize=1)
def registry() -> Mapping[str, Entry]:
    """Read the input definitions packaged with BrainToken."""
    return MappingProxyType(
        {
            key: _entry(key, entry)
            for name in CHECKPOINTS
            for key, entry in checkpoint_config(name)["inputs"].items()
        }
    )


def get_entry(key: str) -> Entry:
    """Inspect an input by name, for example ``get_entry("human/eeg")``."""
    try:
        return registry()[key]
    except KeyError:
        raise KeyError(f"Unknown input {key!r}. Choose from {', '.join(registry())}.") from None


@lru_cache(maxsize=1)
def _behavior_config() -> dict:
    return _read("variables")


def declared_units() -> frozenset[str]:
    return frozenset(_behavior_config()["declared_units"])


def variable(name: str) -> dict:
    table = _behavior_config()["variables"]
    if name not in table:
        raise KeyError(f"Unknown variable {name!r}. See braintoken.behavior_variables().")
    return dict(table[name])
