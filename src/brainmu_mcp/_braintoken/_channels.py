"""Match MEG triplets and fNIRS chromophores to sensor positions."""

import re

_ELEKTA_CHANNEL = re.compile(r"(?:MEG\s*)?(\d{3})([123])", re.IGNORECASE)


def elekta_position_slot(name: str) -> tuple[str, int] | None:
    """Return the sensor site and component index of an Elekta channel."""
    match = _ELEKTA_CHANNEL.fullmatch(str(name).strip())
    if match is None:
        return None
    return "MEG" + match[1], int(match[2]) - 1


FNIRS_CHROMOPHORES = (
    "hbo",
    "hbo2",
    "o2hb",
    "oxyhb",
    "oxy",
    "hbr",
    "hhb",
    "deoxyhb",
    "deoxy",
    "hbt",
    "thb",
)


_CHROMO = "|".join(sorted(FNIRS_CHROMOPHORES, key=len, reverse=True))


_CHROMO_TAIL_RE = re.compile(
    rf"(?:[\s_\-.]+|[\s_\-.]*(?=[(\[])|(?<=[0-9]))"
    rf"(?:\(\s*(?:{_CHROMO})\s*\)|\[\s*(?:{_CHROMO})\s*\]|(?:{_CHROMO}))$",
    re.IGNORECASE,
)


_CHROMO_HEAD_RE = re.compile(
    rf"^(?:\(\s*(?:{_CHROMO})\s*\)|\[\s*(?:{_CHROMO})\s*\]|(?:{_CHROMO}))[\s_\-.]+", re.IGNORECASE
)


def strip_chromophore(core: str) -> str:
    """Remove the leading or trailing chromophore label from an fNIRS channel name."""
    out = _CHROMO_HEAD_RE.sub("", _CHROMO_TAIL_RE.sub("", core)).strip(" _-.")
    return out or core
