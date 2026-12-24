"""Select the supported sample rate and enforce count-bin constraints."""
import numpy as np

from .contracts import ContractError, canonical_json, require


def source_rate_hz(*, fs_nominal: float, bin_size_s: float | None) -> float:
    """Return the highest source rate. Bin width limits counts and rates to avoid upsampling."""
    return (1.0 / bin_size_s) if bin_size_s else fs_nominal


class RateBoundaryError(ContractError):
    """A source cannot satisfy both its supported range and count semantics."""
    def __init__(self, boundary):
        self.boundary = boundary
        super().__init__("count no-upsampling conflicts with support minimum: " + canonical_json(boundary))


def resolve_rate(entry, *, source_hz, count_source_hz=None, has_count_source=None,
                 pseudo_time=False, source_id=None):
    """Precise native rate plus existing augmentation bins; clamp only to bounds.

    This Tokenizer rate policy does not change the registry's MLLM rate set.
    Count-like slots use their actual source bin rate as a hard upper bound.
    """
    require(np.isfinite(source_hz) and source_hz > 0, "source_hz must be finite and positive")
    native = float(source_hz)
    special = ("pseudo_time" if pseudo_time else "native_TR" if entry.layout == "volume_4d"
               else "native_samples" if entry.resample == "none" else None)
    if special:
        return dict(policy="native_rate_v1", native_rate_hz=native, effective_native_hz=native,
                    supported_rate_hz=None, native_clamped=False, clamp_reason=None,
                    candidates_hz=[native], time_semantics=special)
    bounds = tuple(entry.supported_rate_hz)
    require(len(bounds) == 2, f"{entry.key}: explicit supported rate range is missing")
    low, high = bounds
    modes = {entry.resample, *(slot.resample for slot in entry.slots)}
    require(has_count_source in (None, True, False), "invalid count-source mode")
    require(has_count_source is not False or count_source_hz is None, "contradictory count-source rate")
    if count_source_hz is None and has_count_source is not False and "count_conserve" in modes:
        count_source_hz = native
    if count_source_hz is not None:
        require(np.isfinite(count_source_hz) and count_source_hz > 0, "invalid source count bin rate")
        if count_source_hz < low:
            raise RateBoundaryError(dict(entry=entry.key, source=source_id, native_rate_hz=native,
                count_source_hz=float(count_source_hz), supported_rate_hz=list(bounds),
                constraint="count_conserve_no_upsampling", resolution="requires_source_specific_adjudication"))
    effective = min(high, max(low, native))
    candidates = {float(v) for v in entry.rate_candidates if low <= v <= high and v <= native}
    candidates.add(effective)
    if count_source_hz is not None:
        candidates = {v for v in candidates if v <= count_source_hz}
        require(effective <= count_source_hz, "native rate exceeds count bin support")
    return dict(policy="native_rate_v1", native_rate_hz=native, effective_native_hz=effective,
                supported_rate_hz=list(bounds), native_clamped=effective != native,
                clamp_reason="below_minimum" if native < low else "above_maximum" if native > high else None,
                candidates_hz=sorted(candidates), time_semantics="continuous_seconds")
