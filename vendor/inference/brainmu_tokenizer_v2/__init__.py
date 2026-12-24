"""BrainToken inference.

    import brainmu_tokenizer_v2 as bt
    tok = bt.load("weights/human", device="cuda")
    [obs] = tok.prepare("human/eeg", eeg_volts, fs=250.0, channel_names=names)
    [enc] = tok.encode([obs])                 # enc.ids: [n_tokens, 8] codebook ids
    [rec] = tok.decode([enc], masks=[obs])    # window-normalized reconstruction
    physical = obs.to_physical(rec)           # back to volts

See ``_vendor/VENDOR.json`` for the source and bundled file digests.
"""
from .api import CODE_DIM, CODEBOOK_SIZE, N_CODEBOOKS, Encoded, Tokenizer, load, strict_fp32
from .checkpoints import public_checkpoint
from .preprocess import (GroupSignal, Prepared, PreprocessError, VolumeStatistics, prepare_behavior,
                         prepare_grid, prepare_volume, rate_resolution, volume_statistics, window_length)
from .side import SideInfo, side_info, static_maps

__version__ = "1.2.1.dev2"
__all__ = ["load", "public_checkpoint", "Tokenizer", "Encoded", "Prepared", "GroupSignal", "PreprocessError", "VolumeStatistics",
           "prepare_grid", "prepare_behavior", "prepare_volume", "volume_statistics", "rate_resolution",
           "window_length", "side_info", "SideInfo", "static_maps", "strict_fp32", "N_CODEBOOKS", "CODEBOOK_SIZE", "CODE_DIM", "__version__"]
