from __future__ import annotations

from typing import Any

import brainmu_tokenizer_v2 as bt
from brainmu_tokenizer_v2 import preprocess as pp
from brainmu_tokenizer_v2._vendor import _behavior_shim
from brainmu_tokenizer_v2._vendor.data.registry import registry as _load_registry

ENTRY_NOTES: dict[str, list[str]] = {
    "human/eeg": [
        "Physical unit MUST be Volts (V), NOT microvolts (uV). If raw recording is in uV, multiply by 1e-6.",
        "Do NOT pre-filter, notch-filter, re-reference, detrend, or z-score before encoding; training used unit conversion only.",
        "Native fs is kept within [128, 1024] Hz. If >30 Hz gamma content matters and native fs < 256 Hz, band-limited upsample to >= 256 Hz before encoding.",
        "Exclude non-EEG auxiliary/trigger/EOG/EMG columns (e.g., IO, TRIG, VEOG, HEOG, EKG, EMG); route EOG/EKG/EMG to behavior/continuous instead.",
    ],
    "human/ieeg": [
        "Covers intracranial EEG, SEEG, and ECoG. Physical unit: V (group 'ieeg') or arbitrary units (group 'ieeg_au').",
        "Do NOT pre-filter, re-reference, or z-score. Keep >= 256 Hz if >30 Hz high-gamma content matters.",
    ],
    "human/meg": [
        "Three slots per physical sensor position: slot 0 = radial ('mag' in T or 'grad_axial' in T), slots 1 & 2 = planar gradients ('grad_planar' in T/m).",
        "Elekta channel names ending in 1/2/3 auto-pair onto one row; for CTF/4D/other systems, pass explicit positions and slots.",
        "If >30 Hz content matters (especially Elekta at 300 Hz), read at >= 800 Hz or band-limited upsample to >= 800 Hz first.",
    ],
    "human/fnirs": [
        "Physical unit MUST be Molar concentration (M) for both 'hbo' (slot 0) and 'hbr' (slot 1), NOT raw light intensity, optical density, or uM.",
        "Pass matching source-detector pair names in channel_names_hbo and channel_names_hbr (e.g., 'S1_D1') so both chromophores share one row. Maximum window is 30 s.",
    ],
    "human/fmri_dynamic": [
        "Use the MNI 2 mm RAS grid (97 x 115 x 97). Provide a complete run or indexed frames with original run statistics.",
        "Whole-run voxel statistics standardize each 2-frame window. Use the same run statistics for indexed excerpts.",
    ],
    "human/fmri_static": [
        "Pass the same original frames or run as for dynamic encoding. Do not substitute the mean and std maps for frames.",
        "Computes two static whole-run maps on MNI 2 mm RAS (97 x 115 x 97): slot 0 = temporal mean map, slot 1 = clipped log temporal std map.",
    ],
    "monkey/eeg": [
        "Scalp EEG in Volts (V), native fs clamped to [128, 1024] Hz. Do NOT filter or z-score.",
    ],
    "monkey/ieeg": [
        "Intracranial EEG / ECoG in Volts (V), native fs clamped to [128, 1024] Hz. Keep >= 256 Hz if >30 Hz matters.",
    ],
    "monkey/spike": [
        "Accepts 'spike_count' (counts per bin) or 'spike_rate' (Hz), plus mandatory bin_size_s (with fs = 1 / bin_size_s).",
        "Count-conserving overlap resampling in [5, 60] Hz, scale-only RMS normalization (no mean subtraction). Counts are never upsampled.",
    ],
    "monkey/calcium": [
        "Formal monkey/calcium accepts inferred 'event' ONLY (unit 'au', scale-only). Raw dF/F ('dff') is REJECTED.",
    ],
    "monkey/fmri_dynamic": [
        "Use the MEBRAIN 1 mm RAS grid (102 x 102 x 102). Provide a complete run or indexed frames with original run statistics.",
    ],
    "monkey/fmri_static": [
        "Two static whole-run maps (mean, clipped log std) on MEBRAIN 1 mm RAS (102 x 102 x 102).",
    ],
    "mouse/eeg": [
        "Single-row canvas (1 x 5,120) in Volts (V). Multi-channel mouse EEG (e.g., 2 or 4 channels) automatically splits into 1 row block per channel.",
    ],
    "mouse/calcium": [
        "Preserve timestamps_s and the measured t_end_s. For binned calcium, average behavior over those bins if available.",
        "Two slots per cell/ROI: slot 0 = 'dff' (centered & scaled), slot 1 = 'event' (scale-only). Supply identical cell/ROI names in channel_names_dff and channel_names_event to pair slots.",
    ],
    "mouse/spike": [
        "Accepts 'spike_count' ONLY (counts per bin; if starting from spike timestamps, bin into counts first) plus mandatory bin_size_s (fs = 1 / bin_size_s), read in [5, 60] Hz.",
    ],
    "behavior/continuous": [
        "Encodes one 1-D physical behavioral/physiological series per call at native sampling rate (no resampling; max 7,680 samples = 960 tokens per window).",
        "variable MUST be a declared name in behavior_variables (e.g., 'running_speed', 'emg', 'ecg', 'eog', 'eye_pos', 'pupil_area', 'psg_spo2').",
        "psg_spo2 MUST be in percent (e.g., 97.0, NOT 0.97). Four pose confidence scores (*_likelihood) are excluded by default.",
    ],
}

CANONICAL_NPZ_SCHEMAS: dict[str, dict[str, Any]] = {
    "single_group_grid": {
        "applies_to": [
            "human/eeg",
            "human/ieeg",
            "monkey/eeg",
            "monkey/ieeg",
            "monkey/spike",
            "monkey/calcium",
            "mouse/eeg",
            "mouse/spike",
        ],
        "required_keys": {
            "data": "float32 [C, T] (continuous recording) OR float32 [W, C, T] (pre-sliced windows); use NaN for missing/bad samples",
            "fs": "float scalar, native sampling rate in Hz",
        },
        "optional_keys": {
            "trial_id": "String or integer [W] for pre-sliced windows. Include window_times_s for external alignment.",
            "channel_regions": "String [C] user labels. Leave unknown entries empty.",
            "channel_xyz": "Finite [C,3] coordinates. Supply space and xyz_unit (m, cm or mm).",
            "unit": "str scalar physical unit (e.g., 'V', 'count', 'Hz', 'au')",
            "group": "str scalar sensor group (e.g., 'eeg', 'ieeg', 'spike_count', 'spike_rate', 'event')",
            "channel_names": "1-D str array [C]; keep identical channel order across windows/subjects (pad missing channels with NaN rows)",
            "bin_size_s": "float scalar (required for spike_count / spike_rate; typically 1.0 / fs)",
            "t_start_s": "float scalar start timestamp of sample 0 for continuous [C, T] data (default 0.0)",
            "t_end_s": "Optional measured right edge of the last sample in seconds, with timestamps_s.",
            "timestamps_s": "float64 [T] strictly increasing acquisition times for continuous data, used for both window and token edges",
            "window_times_s": "float64 [W, 2] explicit [start_s, end_s] per window when data is [W, C, T]",
        },
    },
    "multi_group_grid": {
        "applies_to": ["human/meg", "human/fnirs", "mouse/calcium"],
        "required_keys": {
            "groups": "1-D str array listing group names, e.g. ['hbo', 'hbr'] or ['dff', 'event'] or ['mag', 'grad_planar']",
            "data_<group>": "float32 [C_g, T_g] OR [W, C_g, T_g] for each group in groups. All groups must cover the same duration (1 microsecond tolerance).",
            "fs_<group>": "float scalar native sampling rate in Hz for each group (or a single shared 'fs')",
        },
        "optional_keys": {
            "trial_id": "String or integer [W] for pre-sliced windows. Include window_times_s for external alignment.",
            "t_end_s": "Optional measured right edge of the last sample in seconds, with timestamps_s.",
            "timestamps_s": "Strictly increasing [T] seconds when all groups share one continuous sample clock.",
            "channel_regions_<group>": "String [C_g] user labels per group. Leave unknown entries empty.",
            "channel_xyz_<group>": "Finite [C_g,3] for each group, with a shared space and xyz_unit (m, cm or mm).",
            "unit_<group>": "str scalar physical unit per group",
            "channel_names_<group>": "1-D str array [C_g] (used to pair HbO/HbR optode pairs, Elekta MEG triplets, or mouse dF/F+event ROIs)",
            "positions_<group>": "1-D str array [C_g] explicit row/position names (required for non-Elekta CTF/4D MEG)",
            "slots_<group>": "1-D int array [C_g] explicit slot indices",
            "t_start_s": "float scalar start timestamp (default 0.0)",
            "window_times_s": "float64 [W, 2] explicit [start_s, end_s] per window",
        },
    },
    "behavior_1d": {
        "applies_to": ["behavior/continuous"],
        "required_keys": {
            "data": "float32 [T] (continuous 1-D series) OR float32 [W, T] (pre-windowed)",
            "variable": "str scalar from the admitted behavior vocabulary (query get_model_contracts(include_behavior_vocab=True))",
            "fs": "float scalar native sampling rate in Hz (or supply strictly increasing timestamps_s [T])",
        },
        "optional_keys": {
            "unit": "str scalar source physical unit (e.g. 'V', 'cm/s', '%', 'px', 'au')",
            "t_end_s": "Optional measured right edge of the last sample in seconds, with timestamps_s.",
            "timestamps_s": "float64 [T] strictly increasing sample timestamps in seconds",
            "window_times_s": "float64 [W, 2] explicit [start_s, end_s] per window",
            "trial_id": "String or integer [W] for pre-sliced windows. Include fs and window_times_s for external alignment.",
            "allow_excluded": "bool scalar (default False)",
        },
    },
    "fmri_volume_4d": {
        "applies_to": ["human/fmri_dynamic", "human/fmri_static", "monkey/fmri_dynamic", "monkey/fmri_static"],
        "required_keys": {"tr_s": "Repetition time in seconds. Also supply exactly one of the following inputs."},
        "one_of": {
            "complete_run": {
                "run": "[T, X, Y, Z] registered to MNI 2mm RAS (97,115,97) or MEBRAIN 1mm RAS (102,102,102)",
                "template_mask": "Binary brain mask [X,Y,Z] on the same template grid",
            },
            "excerpt": {
                "frames": "Observed frames [K,X,Y,Z] on the same registered grid as a full run.",
                "frame_indices": "Strictly increasing zero-based source frame numbers [K]. Gaps split windows.",
                "n_frames": "Total number of frames in the original recording.",
                "brain_mask": "Binary mask of valid voxels from the original recording.",
                "mean_volume": "Original whole-run mean [X,Y,Z].",
                "std_volume": "Original whole-run population standard deviation [X,Y,Z].",
                "std_floor": "Positive scale floor from BrainToken volume_statistics.",
                "global_mean": "Whole-run global mean.",
                "global_std": "Whole-run global standard deviation.",
            },
        },
        "optional_keys": {
            "affine": "4x4 voxel-to-world transform in mm. Supply with space to enable fMRI ROI selection.",
            "space": "Use the exact registered space for both the scan and ROI. For BIDS use the space entity alone, excluding res and other entities.",
            "template_affine": "4x4 affine of template_mask. Checked against the run when supplied.",
            "frame_pairs": "Complete dynamic runs only. Integer [W, 2] indices [start, stop) selecting 1 or 2 frames. Defaults to consecutive pairs including a single final odd frame. Normalization always uses the complete run.",
            "t_start_s": "Reference time of original frame 0 in seconds. Default zero. Frame i uses t_start_s + i * tr_s.",
            "StartTime": "From the matching corrected BOLD JSON. Use as t_start_s, never add both.",
            "RepetitionTime": "Optional sidecar TR in seconds. Must agree with tr_s.",
        },
    },
}


def describe_entry(entry_key: str) -> dict[str, Any]:
    reg = _load_registry()
    if entry_key not in reg:
        raise KeyError(f"Unknown brainµ entry {entry_key!r}. Valid entries: {sorted(reg.keys())}")
    e = reg[entry_key]
    route = "behavior" if entry_key.startswith("behavior/") else entry_key.split("/")[0]
    full_tokens = (
        int(pp.full_window_tokens(e))
        if e.layout == "grid_2d" and entry_key != "behavior/continuous"
        else int(e.max_tokens)
    )
    if entry_key == "behavior/continuous":
        schema_family = "behavior_1d"
    elif e.layout == "volume_4d":
        schema_family = "fmri_volume_4d"
    elif entry_key in CANONICAL_NPZ_SCHEMAS["multi_group_grid"]["applies_to"]:
        schema_family = "multi_group_grid"
    else:
        schema_family = "single_group_grid"

    return {
        "entry": entry_key,
        "route": route,
        "layout": e.layout,
        "representation": e.representation,
        "in_slots": int(e.in_channels),
        "canvas_shape": list(e.canvas),
        "patch_shape": list(e.patch),
        "full_window_max_tokens": full_tokens,
        "codebook_spec": {
            "n_codebooks": bt.N_CODEBOOKS,
            "codebook_size": bt.CODEBOOK_SIZE,
            "bits_per_token": 96,
            "encoder_feature_dim": 1024,
            "prequant_dim": 64,
            "codevec_dim": 64,
            "decoder_feature_dim": 1024,
        },
        "accepted_groups_and_units": dict(e.accepts_groups),
        "supported_rate_hz": list(e.supported_rate_hz) if e.supported_rate_hz else "native_rate_or_TR",
        "rate_candidates_hz": list(e.rate_candidates),
        "canonical_npz_schema": schema_family,
        "npz_fields": CANONICAL_NPZ_SCHEMAS[schema_family],
        "critical_rules": ENTRY_NOTES.get(entry_key, []),
    }


def get_contracts_payload(entry: str | None = None, include_behavior_vocab: bool = False) -> dict[str, Any]:
    reg = _load_registry()
    if entry is not None:
        payload: dict[str, Any] = {"entry_contract": describe_entry(entry)}
    else:
        payload = {
            "tokenizer_version": bt.__version__,
            "design_principle": (
                "brainµ-mcp enforces the native input contracts of brainµ. When working with raw lab formats "
                "(Parquet, EDF/FIF, NWB, NIfTI, MAT, CSV), inspect the raw files first, convert them into one of "
                "the canonical .npz schemas below (preserving physical SI units without pre-filtering or z-scoring), "
                "call validate_prepared_input, and then call encode_neural."
            ),
            "routes": {
                "human": ["human/eeg", "human/ieeg", "human/meg", "human/fnirs", "human/fmri_dynamic", "human/fmri_static"],
                "monkey": ["monkey/eeg", "monkey/ieeg", "monkey/spike", "monkey/calcium", "monkey/fmri_dynamic", "monkey/fmri_static"],
                "mouse": ["mouse/eeg", "mouse/calcium", "mouse/spike"],
                "behavior": ["behavior/continuous"],
            },
            "entries_summary": {
                k: {
                    "groups_units": dict(reg[k].accepts_groups),
                    "canvas": list(reg[k].canvas),
                    "patch": list(reg[k].patch),
                    "rate_range_hz": list(reg[k].supported_rate_hz) if reg[k].supported_rate_hz else "native",
                    "schema": describe_entry(k)["canonical_npz_schema"],
                }
                for k in sorted(reg.keys())
            },
            "canonical_npz_schemas": CANONICAL_NPZ_SCHEMAS,
            "companion_vision_encoder": {
                "model_family": "SigLIP2",
                "tool": "encode_visual_siglip",
                "accepted_inputs": ["video file (.mp4/.avi/.mov)", "directory of frame images", ".npz with images [N,H,W,3] uint8 + timestamps_s [N]"],
            },
        }

    if include_behavior_vocab or entry == "behavior/continuous":
        raw_table = _behavior_shim._table()
        admitted = {
            k: {"normalize": v.get("normalize"), **({"range": v["range"]} if "range" in v else {})}
            for k, v in sorted(raw_table["variables"].items())
            if v.get("include") and k not in pp.EXCLUDED_BEHAVIOR_VARIABLES
        }
        payload["behavior_vocabulary"] = {
            "declared_units": sorted(_behavior_shim.declared_units()),
            "excluded_by_default": sorted(pp.EXCLUDED_BEHAVIOR_VARIABLES),
            "admitted_count": len(admitted),
            "admitted_variables": admitted,
        }
    return payload
