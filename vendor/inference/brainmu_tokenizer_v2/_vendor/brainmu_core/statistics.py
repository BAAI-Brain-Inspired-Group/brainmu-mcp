"""Numerical scale floors for physical signal units."""
import numpy as np

from .contracts import require

STD_FLOOR_ABS = 1e-6
STD_FLOOR_REL = 0.05
# Scale the absolute tolerance to the engineering unit of each sensor.
STD_REFERENCE_SCALE = {
    "V": 1e-6, "uV": 1.0, "µV": 1.0,
    "T": 1e-15, "fT": 1.0, "T/m": 1e-13, "fT/cm": 1.0,
    "M": 1e-6, "uM": 1.0, "µM": 1.0,
    "Hz": 1.0, "count": 1.0, "dff": 1.0, "au": 1.0,
}


def compute_std_floor(std: np.ndarray, *, unit: str, valid: np.ndarray | None = None) -> float:
    """Unit-aware numerical floor; the relative part uses valid nonzero channels."""
    require(unit in STD_REFERENCE_SCALE, f"std floor: unknown unit {unit!r}")
    absolute = STD_FLOOR_ABS * STD_REFERENCE_SCALE[unit]
    sel = std if valid is None else std[valid]
    sel = sel[np.isfinite(sel) & (sel > 0)]
    if sel.size == 0:
        return absolute
    return float(max(absolute, STD_FLOOR_REL * float(np.median(sel))))
