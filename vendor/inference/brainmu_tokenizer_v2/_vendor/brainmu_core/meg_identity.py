"""Map Elekta MEG channels to positions and slots."""
from __future__ import annotations

import re

ELEKTA_POSITION_POLICY = 'elekta_sensor_triplet_v1'
_ELEKTA_CHANNEL = re.compile(r'(?:MEG\s*)?(\d{3})([123])', re.IGNORECASE)


def elekta_position_slot(name: str) -> tuple[str, int] | None:
    """Return the sensor site and mag/planar slot; never guess another device."""
    match = _ELEKTA_CHANNEL.fullmatch(str(name).strip())
    if match is None:
        return None
    return 'MEG' + match[1], int(match[2]) - 1
