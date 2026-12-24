"""Validation for the inference registry and rate policy."""
import json
from typing import Any, Iterable, Mapping

CONTRACT_IDS = frozenset({"brainmu_modality_registry_v1", "window_norm_v1"})


class ContractError(ValueError):
    """Input or registry contract violation."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def require_contract(obj: Mapping[str, Any], expected: str, *, where: str) -> None:
    """Verify the artifact contract field. Reject missing fields and version mismatches."""
    require(expected in CONTRACT_IDS, f"Unregistered contract ID: {expected}")
    got = obj.get("contract")
    require(got is not None, f"{where}: missing contract field (expected {expected})")
    require(got == expected, f"{where}: expected contract {expected}, got {got}")


def require_enum(value: Any, allowed: Iterable[Any], *, field: str, where: str) -> None:
    allowed = tuple(allowed)
    require(value in allowed, f"{where}: {field}={value!r} must belong to {allowed}")


def canonical_json(obj: Any) -> str:
    """Serialize deterministically so key ordering does not affect the hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
