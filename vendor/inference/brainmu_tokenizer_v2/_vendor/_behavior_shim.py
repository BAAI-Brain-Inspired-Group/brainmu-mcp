"""Supported behavioral variables, normalization policies, ranges and units."""
import json
from functools import lru_cache
from pathlib import Path


READER_UNITS = frozenset({"%"})


@lru_cache(None)
def _table():
    return json.loads((Path(__file__).parent / "behavior_variables.json").read_text())


def declared_units():
    """Units declared by the vocabulary or the reader."""
    return frozenset(_table()["declared_units"]) | READER_UNITS


def variable(name):
    """`include`, `normalize` and (fixed_range only) `range` of one second-version Behavior variable."""
    table = _table()["variables"]
    if name not in table:
        raise KeyError(f"undeclared Behavior variable {name!r}; known: {sorted(table)}")
    return dict(table[name])
