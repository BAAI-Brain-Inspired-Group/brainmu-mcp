"""Match fNIRS channels by source-detector position."""
import re


FNIRS_CHROMOPHORES = ("hbo", "hbo2", "o2hb", "oxyhb", "oxy", "hbr", "hhb", "deoxyhb", "deoxy", "hbt", "thb")


_CHROMO = "|".join(sorted(FNIRS_CHROMOPHORES, key=len, reverse=True))


_CHROMO_TAIL_RE = re.compile(rf"(?:[\s_\-.]+|[\s_\-.]*(?=[(\[])|(?<=[0-9]))"
                             rf"(?:\(\s*(?:{_CHROMO})\s*\)|\[\s*(?:{_CHROMO})\s*\]|(?:{_CHROMO}))$", re.IGNORECASE)


_CHROMO_HEAD_RE = re.compile(rf"^(?:\(\s*(?:{_CHROMO})\s*\)|\[\s*(?:{_CHROMO})\s*\]|(?:{_CHROMO}))[\s_\-.]+",
                             re.IGNORECASE)


def strip_chromophore(core: str) -> str:
    """An fNIRS source-detector channel name without its chromophore marker: the position both chromophores share
    (one row per source-detector position, HbO in slot 0, HbR in slot 1; the trainer joins the two groups by
    ``position_id``). A name that is the marker alone is kept as it is."""
    out = _CHROMO_HEAD_RE.sub("", _CHROMO_TAIL_RE.sub("", core)).strip(" _-.")
    return out or core
