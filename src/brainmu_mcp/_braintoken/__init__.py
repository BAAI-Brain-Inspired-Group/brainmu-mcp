"""BrainToken models and signal processing tools."""

from ._model.quantization import CODE_DIM, CODEBOOK_SIZE, N_CODEBOOKS
from ._precision import strict_fp32
from .api import Encoded, Tokenizer
from .loading import REPO_IDS, load
from .preprocess import (
    GroupSignal,
    Prepared,
    PreprocessError,
    VolumeStatistics,
    behavior_variables,
    prepare_behavior,
    prepare_grid,
    prepare_volume,
    rate_resolution,
    volume_statistics,
    window_length,
)
from .registry import CHECKPOINTS, Entry, get_entry
from .side import SideInfo, side_info, static_maps

__version__ = "0.1.0"

__all__ = [
    "Tokenizer",
    "Encoded",
    "load",
    "REPO_IDS",
    "strict_fp32",
    "N_CODEBOOKS",
    "CODEBOOK_SIZE",
    "CODE_DIM",
    "CHECKPOINTS",
    "Entry",
    "GroupSignal",
    "Prepared",
    "PreprocessError",
    "VolumeStatistics",
    "get_entry",
    "behavior_variables",
    "prepare_behavior",
    "prepare_grid",
    "prepare_volume",
    "rate_resolution",
    "volume_statistics",
    "window_length",
    "SideInfo",
    "side_info",
    "static_maps",
    "__version__",
]
