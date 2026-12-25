from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import tarfile
import threading
import zipfile
from pathlib import Path
from typing import Any, Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__, results
from .analysis.cohort import Cohort
from .clients import bundled_skill_path, install_bundled_skill, register_agent_clients

# These workflows choose a particular model or analysis protocol. Keep them available
# by name for existing studies, without making them competing default entry points.
OPTIONAL_TOOLS = {
    "assess_and_preprocess_signal": "Check voltage quality and prepare a separate filtered recording.",
    "run_standard_neuro_analysis": "Compare band power across stages on a filtered recording.",
    "summarize_neural_bundle": "Plot channel outliers and transitions for native recordings.",
    "analyze_neural_probe": "Test lags and within-recording circular shifts.",
    "analyze_latent_trajectories": "Plot trajectories and align them across modalities.",
    "interpret_task_representations": "Compare patches by region and time and cluster codes.",
    "encode_visual_siglip": "Encode images or video with SigLIP2 and align to neural windows (vision extra).",
}

SERVER_INSTRUCTIONS = (
    "Start from the available data. For new recordings use get_model_contracts, validate_prepared_input "
    "and encode_neural. For BrainRosetta use search_brainrosetta_datasets online or "
    "inspect_brainrosetta_dataset locally. For saved tokens use inspect_neural_bundle. "
    "Match observations by ID or time. To explore similarity without an outcome use "
    "relate_neural_representations. To predict one outcome use compare_neural_representations. "
    "For a panel or multiple sessions use run_multivariable_decoding. Compare individual components "
    "and combinations together. Save reusable components with export_features=true. Inspect a saved "
    "readout with compare_neural_representations(features_npz_path=...). "
    "Check timing, exclusions and what was held out. Use server_status for weights and optional workflows."
)


class BrainmuServer(MCPServer):
    """Reject unrecognized options before an analysis runs with unintended defaults."""

    async def list_tools(self):
        tools = await super().list_tools()
        for tool in tools:
            tool.input_schema["additionalProperties"] = False
        return tools

    async def call_tool(self, name, arguments, context=None):
        for tool in await self.list_tools():
            if tool.name == name:
                extra = arguments.keys() - tool.input_schema["properties"].keys()
                if extra:
                    raise ToolError(f"Unknown arguments for {name}: {', '.join(sorted(extra))}. "
                                    "Check the input schema before running the analysis.")
                break
        return await super().call_tool(name, arguments, context)


mcp = BrainmuServer(
    name="brainmu",
    title="brainµ Neural & Multimodal Representation MCP",
    instructions=SERVER_INSTRUCTIONS,
    version=__version__,
)


def _as_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


T = TypeVar("T", bound=results.Result)
_PLOT_LOCK = threading.Lock()


def _tool_message(text: str) -> str:
    # Network clients can embed signed URLs in exception messages.
    return re.sub(r"https?://\S+", "[URL omitted]", text, flags=re.IGNORECASE)


def _execute(model: type[T], function, *, diagnostic: bool = False, **kwargs: Any) -> T:
    """Validate tool results once and preserve recoverable input errors for the caller."""
    try:
        if model in (results.Preprocessing, results.Report, results.Probe, results.VisualBundle):
            # Matplotlib uses process-wide state even with a noninteractive backend.
            with _PLOT_LOCK:
                data = function(**kwargs)
        else:
            data = function(**kwargs)
    except KeyError as exc:
        raise ToolError(_tool_message(f"Missing field {exc}. Check the input contract.")) from exc
    except (ValueError, OSError, RuntimeError, ImportError, MemoryError, zipfile.BadZipFile, tarfile.TarError, EOFError) as exc:
        detail = _tool_message(str(exc))
        if isinstance(exc, MemoryError) or "out of memory" in detail.lower():
            detail = "Out of memory. Reduce the input size or use a device with more free memory."
        elif isinstance(exc, (EOFError, zipfile.BadZipFile, tarfile.TarError)):
            detail = "The input archive is incomplete or invalid. Check the source file."
        raise ToolError(f"{type(exc).__name__}: {detail}") from exc
    if not diagnostic and data.get("status") == "error":
        raise ToolError(_tool_message(" ".join([*data["errors"], *data.get("warnings", [])])))
    data.setdefault("status", "ok")
    return model.model_validate(data)


def _created_bundle(function, **kwargs: Any) -> results.Bundle:
    from .representations.bundle import inspect_bundle

    result = _execute(results.Result, function, **kwargs).model_dump()
    inventory = inspect_bundle(result["bundle_dir"])
    return results.Bundle.model_validate({**result, **inventory})


@mcp.resource(
    "brainmu://skill/brainmu-neural-analysis",
    name="brainmu_workflow_skill",
    description="Bundled brainmu-neural-analysis SKILL.md workflow instructions for Claude Code and OpenAI Codex.",
    mime_type="text/markdown",
)
async def resource_bundled_skill() -> str:
    return bundled_skill_path().read_text(encoding="utf-8")


@mcp.prompt(
    name="brainmu_analysis_workflow",
    title="BrainToken data analysis guide",
    description="Read guidance on input preparation, token queries and optional analyses.",
)
async def prompt_analysis_workflow(dataset_path: str = ".") -> str:
    skill_md = bundled_skill_path().read_text(encoding="utf-8")
    return f"{skill_md}\n\nTarget dataset path: {dataset_path}\n"


@mcp.resource(
    "brainmu://contracts/overview",
    name="brainmu_contracts_overview",
    description="BrainToken routes, supported entries and canonical NPZ input schemas.",
    mime_type="application/json",
)
async def resource_contracts_overview() -> str:
    from .braintoken.contracts import get_contracts_payload

    return _as_json(get_contracts_payload(entry=None, include_behavior_vocab=False))


@mcp.resource(
    "brainmu://contracts/entry/{species}/{modality}",
    name="brainmu_entry_contract",
    description="Exact input contract, physical units, sampling rate candidates, and known pitfalls for one brainµ entry.",
    mime_type="application/json",
)
async def resource_entry_contract(species: str, modality: str) -> str:
    from .braintoken.contracts import describe_entry

    return _as_json(describe_entry(f"{species}/{modality}"))


@mcp.resource(
    "brainmu://contracts/behavior-variables",
    name="brainmu_behavior_vocabulary",
    description="Declared behavior/continuous variable names, physical units, and window normalization policies.",
    mime_type="application/json",
)
async def resource_behavior_vocab() -> str:
    from .braintoken.contracts import get_contracts_payload

    return _as_json(get_contracts_payload(entry="behavior/continuous", include_behavior_vocab=True)["behavior_vocabulary"])


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def assess_and_preprocess_signal(
    raw_npz_path: str,
    output_dir: str,
    entry: str = "human/eeg",
    bandpass_low_hz: float | None = None,
    bandpass_high_hz: float | None = None,
    notch_hz: float | None = 50.0,
    apply_car: bool = True,
    regress_eog: bool = True,
    impedance_bad_kohm: float = 100.0,
    artifact_ptp_uv: float = 180.0,
) -> results.Preprocessing:
    """Check voltage recordings and save separate inputs for BrainToken and spectral analysis.

    Flags voltage and impedance outliers. Low correlation alone does not exclude channels.
    Removes DC drift and 50/60 Hz mains line hum, restricts
    to the physiological passband (default 0.5-45 Hz for scalp EEG), applies Common Average Reference across good
    channels and optional EOG regression for clean_neuro_signal.npz (spectral analysis). For encode_neural use
    brainmu_clean_input.npz, which preserves the original waveform in volts with gaps and bad channels masked as NaN.

    Args:
        raw_npz_path: Path to .npz with 'data' [C, T], 'fs', optional 'input_unit' or 'unit' ('V' or 'uV'), 'channel_names',
            'timestamps_s', 'impedance_ohms' [C], 'eog_data' [C_eog, T], and 'stage_json'.
        output_dir: Directory for quality report, cleaned .npz files, and 4-panel QC comparison plot.
        entry: Target brainµ entry (e.g. 'human/eeg', 'human/ieeg').
        bandpass_low_hz: High-pass cutoff in Hz (default 0.5 Hz).
        bandpass_high_hz: Low-pass cutoff in Hz (default 45.0 Hz for scalp EEG, 120.0 Hz for iEEG/MEG).
        notch_hz: Mains powerline notch frequency in Hz (default 50.0; pass 60.0 or None).
        apply_car: Re-reference to Common Average Reference across good channels (default True).
        regress_eog: Regress out ocular blink channels when 'eog_data' is supplied (default True).
        impedance_bad_kohm: Impedance threshold in kOhm above which an electrode is flagged bad (default 100.0).
        artifact_ptp_uv: Minimum 95th-percentile 1 s peak-to-peak threshold in uV for flagging motion bursts.
    """
    from .analysis.preprocessing import assess_and_preprocess_signal as _assess_and_preprocess

    if (bandpass_low_hz is None) != (bandpass_high_hz is None):
        raise ToolError("Specify both bandpass cutoffs or omit both.")
    bp = (bandpass_low_hz, bandpass_high_hz) if bandpass_low_hz is not None else None
    return _execute(
        results.Preprocessing, _assess_and_preprocess,
        raw_npz_path=raw_npz_path,
        output_dir=output_dir,
        entry=entry,
        bandpass_hz=bp,
        notch_hz=notch_hz,
        apply_car=apply_car,
        regress_eog=regress_eog,
        impedance_bad_kohm=impedance_bad_kohm,
        artifact_ptp_uv=artifact_ptp_uv,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def run_standard_neuro_analysis(
    clean_npz_path: str,
    output_dir: str,
    primary_roi: str = "Sensorimotor (FC/C/CP)",
    peripheral_npz_path: str | None = None,
    baseline_window_s: tuple[float, float] | None = None,
) -> results.Report:
    """Compare band power by stage and report a spectrogram relative to baseline.

    Uses a filtered voltage recording. Inspect valid sample counts and repeated blocks.

    Args:
        clean_npz_path: Path to clean_neuro_signal.npz produced by assess_and_preprocess_signal.
        output_dir: Directory for standard_neuro_report.json and Figure 2.
        primary_roi: Anatomical ROI group to feature in spectrogram (e.g. 'Sensorimotor (FC/C/CP)', 'Occipital-Parietal (P/PO/O)').
        peripheral_npz_path: Single synchronized peripheral stream with fs or timestamps_s.
        baseline_window_s: Baseline [start, end) in seconds from recording start. Defaults to the first stage.
    """
    from .analysis.neuro_standard import run_standard_neuro_analysis as _run_std_neuro

    return _execute(
        results.Report, _run_std_neuro, clean_npz_path=clean_npz_path, output_dir=output_dir,
        primary_roi=primary_roi, peripheral_npz_path=peripheral_npz_path, baseline_window_s=baseline_window_s,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def run_multivariable_decoding(
    output_dir: str,
    bundle_dir: str | None = None,
    dataset_dir: str | None = None,
    targets_npz_path: str | None = None,
    clean_npz_path: str | None = None,
    n_shifts: int | None = None,
    cohort: Cohort | None = None,
) -> results.Report:
    """Analyze multiple sessions or a panel of targets. For one outcome on one bundle use compare_neural_representations.

    For BrainRosetta supply dataset_dir and cohort. Choose event_type or subject_label and local session_ids.
    Set train_split and test_split for original (pooled), within_subject or cross_subject fits.
    Otherwise use subject or session folds. Named windows_s are [start,end] from sample-local event entries,
    which can be fragments. Check timing, validation, exclusions and subject_summary. Use time_mode='contained'
    to exclude straddling tokens. Set time_bins for spatial and temporal pooling. Optional clean_npz_path
    and cohort.control_dir hold per-session signals for bandpower and auxiliary controls.
    List components and '+' combinations in cohort.representations. segment_stats pools means and log1p
    scales over whole touched segments. Set cohort.baseline for score differences. Use an empty output_dir.
    Set cohort.export_features=true to reuse features_npz_path in compare_neural_representations.

    For a panel supply bundle_dir and targets_npz_path with target_meta_json, matching trial_id or physical window_times_s and aligned targets.
    Optional groups, fold and recording_ids control validation. Circular shifts need two rows per
    recording per fold. n_shifts caps shifts. Check feature_tiers for included window statistics.
    """
    from .analysis.decoding_suite import run_multivariable_decoding as _run_multivar_decoding

    if dataset_dir is not None:
        if bundle_dir is not None or cohort is None:
            raise ToolError("Use dataset_dir with cohort. Omit bundle_dir.")
        bundle_dir = dataset_dir
    if not bundle_dir:
        raise ToolError("Supply dataset_dir and cohort for sessions, or bundle_dir for a panel of targets.")

    return _execute(
        results.Report, _run_multivar_decoding,
        bundle_dir=bundle_dir,
        targets_npz_path=targets_npz_path,
        output_dir=output_dir,
        clean_npz_path=clean_npz_path,
        n_shifts=n_shifts,
        cohort=cohort,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def analyze_latent_trajectories(
    bundle_dir: str,
    output_dir: str,
    feature_tier: str = "auto",
    modalities_npz_path: str | None = None,
    stages: list[dict[str, Any]] | None = None,
    smooth_sigma: float = 0.8,
    paired_npz_paths: dict[str, str] | None = None,
) -> results.Report:
    """Plot state trajectories and align streams by Procrustes and RSA with circular shifts.

    For pairwise similarity alone use relate_neural_representations. Here feature_tier='auto' may
    combine decoder or prequant vectors with normalization statistics. Use a named stage to isolate it.
    Supply paired_npz_paths mapping stream names to aligned numeric targets, or the legacy modalities_npz_path
    with modality_names, stream_0, stream_1, ... arrays and trial_id or physical window_times_s.
    Shifts require a single ordered recording. Optional stages contain label, start_s and end_s
    relative to the first window. smooth_sigma is in windows.
    """
    from .analysis.trajectories import analyze_latent_trajectories as _run_trajectories

    return _execute(
        results.Report, _run_trajectories,
        bundle_dir=bundle_dir,
        output_dir=output_dir,
        feature_tier=feature_tier,
        modalities_npz_path=modalities_npz_path,
        paired_npz_paths=paired_npz_paths,
        stages=stages,
        smooth_sigma=smooth_sigma,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def interpret_task_representations(
    bundle_dir: str,
    output_dir: str,
    targets_npz_path: str | None = None,
    stages: list[dict[str, Any]] | None = None,
    n_token_clusters: int = 4,
) -> results.Report:
    """Representation Interpretability: region x time token attribution and discrete token pattern waveform decoding.

    Compares patch features with targets and clusters discrete codes. Region labels describe the
    observed sensors sharing a patch. Only voltage entries support decoded microvolt examples.

    Args:
        bundle_dir: Path to NeuralBundle directory.
        output_dir: Directory for interpretability_report.json and representation_interpretability.png.
        targets_npz_path: Optional .npz of behavioral/sensory targets (same schema as run_multivariable_decoding).
        stages: Optional list of [{'label': str, 'start_s': float, 'end_s': float}] stage intervals [start_s, end_s) relative to the first window start.
        n_token_clusters: Number of discrete token clusters to analyze (default 4).
    """
    from .analysis.interpretability import (
        interpret_task_representations as _run_interpretability,
    )

    return _execute(
        results.Report, _run_interpretability,
        bundle_dir=bundle_dir,
        output_dir=output_dir,
        targets_npz_path=targets_npz_path,
        stages=stages,
        n_token_clusters=n_token_clusters,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False),
)
def get_model_contracts(entry: str | None = None, include_behavior_vocab: bool = False) -> results.Result:
    """Inspect brainµ's authoritative input contracts before converting raw neural/behavioral datasets.

    Args:
        entry: Optional specific entry key such as 'human/eeg', 'human/meg', 'human/fnirs',
            'human/fmri_dynamic', 'monkey/spike', 'monkey/calcium', 'mouse/calcium', or 'behavior/continuous'.
            Omit to list all 16 entries and all canonical .npz schemas.
        include_behavior_vocab: Set True to list all 178 admitted variable names for 'behavior/continuous'.
    """
    from .braintoken.contracts import get_contracts_payload

    return _execute(results.Result, get_contracts_payload, entry=entry, include_behavior_vocab=include_behavior_vocab)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False),
)
def validate_prepared_input(
    npz_path: str,
    entry: str,
    max_freq_interest_hz: float | None = None,
    rate_hz: float | None = None,
) -> results.Result:
    """Fast CPU-only contract check on a prepared canonical .npz file before GPU tokenization.

    Checks shape, unit plausibility, sampling, paired optodes and signal constraints.
    Verify axis order and units against the source. Values alone cannot establish them.

    Args:
        npz_path: Path to the prepared .npz file on disk.
        entry: Target brainµ entry key (e.g. 'human/eeg', 'mouse/spike', 'behavior/continuous').
        max_freq_interest_hz: Highest neural oscillation frequency (Hz) needed by the researcher's analysis.
        rate_hz: Optional grid read rate, matching the value intended for encode_neural.
    """
    from .braintoken.validator import validate_prepared_npz

    # A failed validation is a successful diagnostic with a list of corrections.
    return _execute(results.Result, validate_prepared_npz, diagnostic=True, npz_path=npz_path,
                    entry_key=entry, max_freq_interest_hz=max_freq_interest_hz, rate_hz=rate_hz)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def encode_neural(
    npz_path: str,
    entry: str,
    output_dir: str,
    representations: list[str] | None = None,
    window_s: float | None = None,
    stride_s: float | None = None,
    rate_hz: float | None = None,
    route_override: str | None = None,
    batch_strict_repro: bool = False,
) -> results.Bundle:
    """Encode neural or behavioral data with brainµ (strict FP32) into a self-contained NeuralBundle on disk.

    Automatically slices continuous recordings into timestamped windows, handles multi-row-block canvases
    (>256 EEG channels, multi-channel mouse EEG, >512 calcium ROIs, >1024 spike units), and bundles side_info
    with provenance hashes. Returns compact metadata and file paths (never raw tensors).

    Args:
        npz_path: Canonical .npz input. See get_model_contracts for fields. For both fMRI entries use
            the same source. Copy StartTime from the matching BOLD JSON into t_start_s, if present.
            Use the original frame_indices and whole-run statistics even for static encoding.
        entry: Target brainµ entry key (e.g. 'human/eeg', 'monkey/spike', 'mouse/calcium', 'behavior/continuous').
        output_dir: New or empty directory for this NeuralBundle. Use a separate path for each encoding.
        representations: ids (8 categorical indices), codevec (64-d lookup) and side_info are always saved.
            Default also saves prequant (64-d before quantization). Request encoder_features or decoder_features
            for final 1024-d states. Include prequant explicitly to keep all three optional token arrays.
        window_s: Duration for continuous signals. For fMRI omit both window_s and stride_s. Provide a complete
            run with tr_s (optional dynamic frame_pairs) or indexed frames with original whole-run statistics.
            For timestamped grids or behavior, optional t_end_s gives the exclusive end of the last observation.
        stride_s: Step in seconds for continuous recordings (defaults to window_s).
        rate_hz: Optional explicit read rate from entry's rate_candidates_hz (defaults to native rate clamped to range).
        route_override: Optional path to a custom exported tokenizer route directory.
        batch_strict_repro: Set True to encode windows strictly one-by-one rather than in batches.
    """
    from .braintoken.encoder import encode_neural_to_bundle

    return _created_bundle(
        encode_neural_to_bundle,
        npz_path=npz_path,
        entry_key=entry,
        output_dir=output_dir,
        representations=representations,
        window_s=window_s,
        stride_s=stride_s,
        rate_hz=rate_hz,
        route_override=route_override,
        batch_strict_repro=batch_strict_repro,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def align_to_neural_windows(
    samples_npz_path: str,
    output_npz_path: str,
    bundle_dir: str | None = None,
    trials_npz_path: str | None = None,
    trial_window_s: list[float] | None = None,
    sync_points_s: list[list[float]] | None = None,
    max_residual_s: float = 0.01,
) -> results.Alignment:
    """Align one timestamped stream to either bundle_dir or a trial table, in seconds.

    trials_npz_path has unique trial_id, onset_s and duration_s (or set relative trial_window_s).
    Optional stimulus_id may repeat. sync_points_s are [source_s, reference_s] pairs mapping
    samples to the bundle or trial clock. Use one for offset, multiple for drift, omit if shared.
    Samples NPZ needs increasing timestamps_s. Alone it yields row ranges. Numeric values [N]
    or [N,D] yield mean targets, NaN for gaps. Add unique event_id for discrete events instead:
    ties allowed, event_id, mapped event_times_s and optional event_values kept in source order.
    Output NPZ sample_ranges index the original rows for each [start_s, end_s) window.
    Read the scalar clock metadata with json.loads(z["clock_json"].item()).
    Check sample_counts for gaps and shared_events for ambiguous assignments.
    Reuse complete numeric targets directly in paired_npz_paths for comparison or similarity.
    """
    from .representations.alignment import align_to_neural_windows as align

    return _execute(results.Alignment, align, bundle_dir=bundle_dir, samples_npz_path=samples_npz_path,
                          output_npz_path=output_npz_path, sync_points_s=sync_points_s, max_residual_s=max_residual_s,
                          trials_npz_path=trials_npz_path, trial_window_s=trial_window_s)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True),
)
def search_brainrosetta_datasets(
    query: str = "", offset: int = 0, limit: int = 20, uri_name: str | None = None,
) -> results.Catalog:
    """Search names and dataset profiles or browse with no query. Offset starts at zero. Limit is 1 to 200.

    Pass a returned uri_name alone to check data_ready, license, modality, reported_bytes and preview_url.
    Readiness is separate from access approval. Never send credentials. Login happens locally.
    """
    from .brainrosetta.catalog import search_brainrosetta_datasets as search

    return _execute(results.Catalog, search, query=query, offset=offset, limit=limit, uri_name=uri_name)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True),
)
def download_brainrosetta_dataset(uri_name: str, output_dir: str) -> results.Download:
    """Download one complete dataset to a new directory with the local BrainRosetta account.

    Check size and access with search_brainrosetta_datasets(uri_name=...) first. Request Access requires
    prior approval. Keep credentials out of tool inputs. Pass each archives[].dataset_dir to
    inspect_brainrosetta_dataset. Check warnings if no v1 archive passed validation.
    Existing tokens need no model download. For transfers over one hour use the official CLI.
    """
    from .brainrosetta.download import download_dataset

    return _execute(results.Download, download_dataset, uri_name=uri_name, output_dir=output_dir)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False),
)
def inspect_brainrosetta_dataset(
    dataset_dir: str, session_id: str | None = None, offset: int = 0, limit: int = 50,
    event_type: str | None = None,
) -> results.Archive:
    """Read a local neurotoken_dataset_v1 catalog. Pages list up to 200 IDs and locally present sessions.
    Use local_session_ids and next_local_offset for files on disk. next_offset pages the full catalog.
    With session_id, offset and limit page samples and event types separately. Check tokens by modality
    for sample QC and available duration. Pass event_type to get event_coverage across this page of local
    sessions or one specified session, grouped by subject, split and modality. Counts are archive entries
    after sample QC. Check omitted_entries before inferring complete label coverage. No network or model required.
    """
    from .brainrosetta.archive import inspect_dataset

    return _execute(results.Archive, inspect_dataset, dataset_dir=dataset_dir, session_id=session_id,
                    offset=offset, limit=limit, event_type=event_type)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def import_brainrosetta_session(
    dataset_dir: str, session_id: str, output_dir: str, modality: str | None = None,
    event_type: str | None = None, event_window_s: list[float] | None = None, time_mode: Literal["center", "contained"] = "center",
    target_kind: Literal["classification", "regression"] = "classification",
) -> results.Bundle:
    """Import existing local tokens into an empty NeuralBundle directory. No model or repeated preprocessing.
    Select a modality for multimodal sessions. By default use one window per valid sample. With event_type,
    save one target per sample-local event entry, possibly a fragment of an experimental block.
    Use target_kind='regression' for continuous numeric values or 'classification' for categories.
    event_window_s=[start,end] in seconds relative to event onset overrides duration, e.g. [3,9] for a delayed
    response. With exactly train and test splits the target file preserves them as a predefined fold.
    Use time_mode='contained' for tokens wholly within each interval. Check skipped counts, retained incomplete_windows
    and the original split before probing. Use bundle_dir for selection and event_targets_npz_path
    for aligned targets. Use run_multivariable_decoding with cohort for multiple sessions.
    """
    from .brainrosetta.archive import import_session

    return _created_bundle(import_session, dataset_dir=dataset_dir, session_id=session_id, output_dir=output_dir,
                          modality=modality, event_type=event_type, event_window_s=event_window_s,
                          time_mode=time_mode, target_kind=target_kind)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def reconstruct_fmri(
    output_npz_path: str, dynamic_bundle_dir: str | None = None, static_bundle_dir: str | None = None,
    dataset_dir: str | None = None, session_id: str | None = None, sample_id: str | None = None,
) -> results.ArrayFile:
    """Restore fMRI intensities from paired dynamic and static codes. Write a new NPZ.
    Provide two native bundles from the same complete run for run[T,X,Y,Z] and its brain_mask.
    Paired indexed excerpts return only observed frames[K,X,Y,Z], original frame_indices and n_frames.
    Both outputs include the actual half-open source frame_pairs in chronological order.
    Or specify a local BrainRosetta dataset_dir, session_id and sample_id for cropped_run, frame_times_s
    and patch_mask. Patch occupancy does not give voxel-level brain boundaries.
    """
    if dynamic_bundle_dir and static_bundle_dir and all(x is None for x in (dataset_dir, session_id, sample_id)):
        from .braintoken.joint import reconstruct_fmri as reconstruct

        return _execute(results.ArrayFile, reconstruct, dynamic_bundle_dir=dynamic_bundle_dir, static_bundle_dir=static_bundle_dir,
                              output_npz_path=output_npz_path)
    if dataset_dir and session_id and sample_id and dynamic_bundle_dir is None and static_bundle_dir is None:
        from .brainrosetta.archive import reconstruct_sample

        return _execute(results.ArrayFile, reconstruct_sample, dataset_dir=dataset_dir, session_id=session_id, sample_id=sample_id,
                              output_npz_path=output_npz_path)
    raise ToolError("Supply both native bundle directories or a local dataset_dir, session_id and sample_id.")


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False),
)
def inspect_neural_bundle(bundle_dir: str, describe: bool = False) -> results.Bundle:
    """Inspect an encoded or imported NeuralBundle without loading weights or writing files.

    Returns selectable token representations, normalization scope, window count, source clock,
    trial IDs and any event targets. Set describe=true for durations, gaps, token counts, valid
    normalization cells and up to 128 channel names and region labels for selection. Use inspect_brainrosetta_dataset for a v1 dataset root.
    """
    from .representations.bundle import inspect_bundle

    return _execute(results.Bundle, inspect_bundle, bundle_dir=bundle_dir, describe=describe)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def select_neural_tokens(
    bundle_dir: str,
    output_npz_path: str,
    trials_npz_path: str | None = None,
    trial_ids: list[str] | None = None,
    trial_window_s: list[float] | None = None,
    time_range_s: list[float] | None = None,
    time_mode: Literal["overlap", "center", "contained"] = "overlap",
    sync_points_s: list[list[float]] | None = None,
    max_residual_s: float = 0.01,
    channels: list[str] | None = None,
    regions: list[str] | None = None,
    roi_npz_path: str | None = None,
    support_npz_path: str | None = None,
    representation: str | list[str] = "ids",
    trial_match: Literal["auto", "id", "time"] = "auto",
) -> results.Selection:
    """Select shared token rows by trial, time or spatial overlap. Writes a new NPZ for comparison or similarity.

    Supply trial_ids for existing trials or trials_npz_path with unique trial_id, onset_s and duration_s
    (or trial_window_s=[lo,hi] relative to onset). stimulus_id can repeat. auto checks time and available IDs.
    Use 'time' for independent event IDs or 'id' to require ID matches. sync_points_s maps [trial_s, neural_s].
    time_range_s is absolute [start,end). 'contained' requires full coverage inside the query.
    Select channels by name, regions by channel_regions, or an fMRI ROI NPZ with roi_mask, affine and space
    on the source grid. support_npz_path can restrict the mask. Static fMRI covers a whole run.
    A patch may span other sensors or voxels. Check token_sensor_bits for observed channels.

    Set representation to one name or a list of available stages. IDs are always included.
    Add side_info for native window_mean and window_log_scale, or segment_stats for archive statistics.
    These cover whole source intervals even for shorter queries. Use source_window_indices or segment_indices
    to locate them. For trial i slice trial_token_indices by trial_offsets[i:i+2]. Check empty_trials.
    """
    from .representations.selection import select_neural_tokens as select

    return _execute(
        results.Selection, select, bundle_dir=bundle_dir, output_npz_path=output_npz_path, trials_npz_path=trials_npz_path,
        trial_ids=trial_ids, trial_match=trial_match, trial_window_s=trial_window_s, time_range_s=time_range_s, time_mode=time_mode,
        sync_points_s=sync_points_s, max_residual_s=max_residual_s, channels=channels, regions=regions,
        roi_npz_path=roi_npz_path, support_npz_path=support_npz_path, representation=representation,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def decode_and_qc(
    bundle_dir: str,
    raw_npz_path: str | None = None,
    max_eval_windows: int = 8,
    save_reconstructed_physical: bool = False,
    route_override: str | None = None,
) -> results.Report:
    """Reconstruct a native encode_neural bundle and compare against its input. For archived fMRI use reconstruct_fmri.

    Computes normalized NMSE and Pearson r against the source recording, physical-domain
    channel correlations, per-band spectral error (<30 Hz, 30-70 Hz, 70-150 Hz) or multi-scale fMRI block r,
    codebook perplexity across all 8 codebooks, and a 3-panel diagnostic figure for visual inspection.

    Args:
        bundle_dir: Path to an existing NeuralBundle directory produced by encode_neural.
        raw_npz_path: Optional override path to the source .npz (defaults to source_npz recorded in manifest.json).
        max_eval_windows: Defaults to 8 evenly spaced windows for QC. Set to the bundle's n_windows
            for full analysis. Check all_windows_decoded before pairing with other recordings.
        save_reconstructed_physical: Save window_<index> arrays [slot,row,time] with NaN padding.
            Match evaluated_windows to window_times_s. Only decoded windows are included.
        route_override: Optional custom tokenizer route directory.
    """
    from .braintoken.encoder import decode_and_qc_bundle

    return _execute(
        results.Report, decode_and_qc_bundle,
        bundle_dir=bundle_dir,
        raw_npz_path=raw_npz_path,
        max_eval_windows=max_eval_windows,
        save_reconstructed_physical=save_reconstructed_physical,
        route_override=route_override,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def summarize_neural_bundle(bundle_dir: str, top_k: int = 5) -> results.Report:
    """Plot native channel outliers and candidate state transitions. For coverage use inspect_neural_bundle(describe=true).

    Writes neural_summary.png for native recordings. For a read-only inventory use inspect_neural_bundle.

    Args:
        bundle_dir: Path to an existing NeuralBundle directory.
        top_k: Number of top outlier channels and top state-transition timestamps to highlight.
    """
    from .braintoken.encoder import summarize_neural_bundle as _summarize_bundle

    return _execute(results.Report, _summarize_bundle, bundle_dir=bundle_dir, top_k=top_k)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True),
)
def encode_visual_siglip(
    media_path: str,
    output_dir: str,
    sample_fps: float = 2.0,
    align_to_bundle: str | None = None,
    text_queries: list[str] | None = None,
    model_variant: str = "auto",
    max_frames: int = 600,
    sync_points_s: list[list[float]] | None = None,
    max_residual_s: float = 0.01,
) -> results.VisualBundle:
    """Extract timestamped SigLIP2 visual embeddings (and optional zero-shot semantic query scores) from paired video/images.

    With align_to_bundle, feed paired_npz_path directly to paired_npz_paths after checking for empty windows.
    Select local weights or a model ID. Loading a remote model may require network access.

    Args:
        media_path: Path to a video file (.mp4/.avi/.mov), directory of images, or .npz with 'images' + 'timestamps_s'.
        output_dir: Directory where the VisualBundle (frame_embeddings.npy, visual_timeline.png, etc.) will be written.
        sample_fps: Frame sampling rate in Hz for video files (default 2.0 fps).
        align_to_bundle: Optional path to a NeuralBundle directory; pools visual embeddings onto the exact neural window_times_s.
        text_queries: Optional list of semantic text descriptions (English or Chinese) for zero-shot frame scoring.
        model_variant: 'auto' prefers local weights then may download the configured fallback.
            'so400m' and 'large' require local files. An explicit hf-hub: ID selects that repository.
        max_frames: Cap on sampled frames per call (default 600).
        sync_points_s: One or more [media_s, neural_s] anchor pairs to correct offset or linear drift.
        max_residual_s: Maximum accepted absolute clock fit error in seconds.
    """
    from .braintoken.vision_siglip import encode_visual_with_siglip

    return _execute(
        results.VisualBundle, encode_visual_with_siglip,
        media_path=media_path,
        output_dir=output_dir,
        sample_fps=sample_fps,
        align_to_bundle=align_to_bundle,
        text_queries=text_queries,
        model_variant=model_variant,
        max_frames=max_frames,
        sync_points_s=sync_points_s,
        max_residual_s=max_residual_s,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False),
)
def relate_neural_representations(
    source_path: str,
    representations: list[str],
    paired_npz_paths: dict[str, str] | None = None,
    feature_window: str | None = None,
) -> results.Relationships:
    """Explore similarity across matched observations without an outcome. For prediction use compare_neural_representations.

    source_path is a bundle directory, selection NPZ or readout with exported features (choose feature_window
    if multiple). List two or more stages, normalization statistics, named paired measurements or '+' combinations.
    paired_npz_paths maps names to numeric targets aligned by trial_id or window_times_s, or observation_id
    for saved features. Include each name in representations. Returns linear and debiased CKA plus Spearman RSA
    per pair, pooling tokens per window or trial.
    Uses all supplied rows, including test rows. Reserve independent data to confirm exploratory findings.
    """
    from .analysis.relations import relate_neural_representations as relate

    return _execute(results.Relationships, relate, source_path=source_path, representations=representations,
                    paired_npz_paths=paired_npz_paths, feature_window=feature_window)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
)
def compare_neural_representations(
    targets_npz_path: str | None = None,
    task_type: Literal["classification", "regression"] | None = None,
    bundle_dir: str | None = None,
    selection_npz_path: str | None = None,
    representations: list[str] | None = None,
    layouts: list[str] | None = None,
    paired_npz_paths: dict[str, str] | None = None,
    alpha: float | None = None,
    output_npz_path: str | None = None,
    baseline: str | None = None,
    export_features: bool = False,
    features_npz_path: str | None = None,
    feature_window: str | None = None,
    gap_s: float = 0.,
) -> results.Comparison:
    """Predict one class label or scalar on shared held-out rows. For similarity use relate_neural_representations.

    Supply bundle_dir OR selection_npz_path with task_type and targets_npz_path containing labels or
    scalar targets matched by trial_id or physical window_times_s. Subsets accept larger tables by unique ID
    or unique intervals on a shared physical clock (1 microsecond tolerance at each end).
    Use fold (-1 trains only), groups, recording_ids or contiguous time. Optional gap_s excludes nearby training
    windows on the same physical clock. Read recall_by_class in classes order for classification.
    Regression reports R² against each training mean, MAE and Pearson r.
    List single components and '+' combinations in representations. Choose saved encoder_features, prequant,
    ids (categorical frequencies), codevec, decoder_features, window_mean, window_log_scale, side_info (both)
    or archive segment_mean, segment_scale, segment_log_scale, segment_stats (mean and log1p scale).
    Statistics cover whole source intervals. paired_npz_paths maps predictor names to separate aligned NPZs
    with numeric targets [rows] or [rows,features]. Keep outcomes separate. Ridge gives blocks equal training
    variance. Set baseline for score minus baseline. A full bundle with a fixed grid supports mean, space,
    time and grid layouts. Selections and unequal window grids support only mean.
    Supply output_npz_path for predictions and export_features=true for reusable mean components (defaults to mean only).

    Pass features_npz_path alone to inspect a saved readout, including cohort predictions. Add representations
    to reuse matching predictions and fit new combinations on the same folds. Choose feature_window if needed.
    Check prediction_source. Score only fold >= 0. For new predictors use observation_id and numeric targets
    or the original bundle alignment. For a new outcome pass observation_id with labels or targets and task_type.
    """
    from .analysis.readouts import compare_neural_representations as compare

    return _execute(
        results.Comparison, compare, bundle_dir=bundle_dir, targets_npz_path=targets_npz_path, task_type=task_type,
        representations=representations, layouts=layouts, alpha=alpha, output_npz_path=output_npz_path,
        selection_npz_path=selection_npz_path, paired_npz_paths=paired_npz_paths, baseline=baseline,
        export_features=export_features, features_npz_path=features_npz_path, feature_window=feature_window, gap_s=gap_s,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False),
)
def analyze_neural_probe(
    bundle_dir: str,
    target_source: str,
    feature_tier: str = "auto",
    task_type: str = "auto",
    max_lag_steps: int = 3,
    n_permutations: int = 200,
    output_dir: str | None = None,
) -> results.Probe:
    """Check lag curves and circular shifts. For single-outcome comparisons use compare_neural_representations.

    Runs block or group CV, removing training windows sharing time with test windows in the same recording.
    Reports linear CKA by median window-center lag, tier comparisons, and within-recording circular controls.

    Args:
        bundle_dir: Path to the NeuralBundle directory (ensure >= 8 windows; use window_s=1.0 in encode_neural for short recordings).
        target_source: Path to a VisualBundle directory (from encode_visual_siglip), another NeuralBundle directory
            or NPZ with 'labels' [W] or 'targets' [W] or [W, K]. Supply trial_id or physical window_times_s [W, 2],
            groups [W] or predefined fold [W] (-1 trains only), recording_ids [W] for separate clocks.
            Circular controls need two rows per recording within each predefined fold.
        feature_tier: 'auto' uses 'codevec' for imported v1 tokens and 'prequant_and_side' otherwise.
            Other choices for native bundles include 'encoder_features', 'prequant', 'codevec', 'decoder_features', 'side_only' and 'decoder_and_side'.
        task_type: 'auto', 'classification', or 'regression'.
        max_lag_steps: Number of window lags (-L..+L) to evaluate for cross-modal temporal lead/lag curves.
        n_permutations: Positive cap on within-recording circular shifts.
        output_dir: Optional directory for probe_report.json and probe_analysis.png (defaults to bundle_dir).
    """
    from .analysis.probe import analyze_neural_probe as _run_probe

    return _execute(
        results.Probe, _run_probe,
        bundle_dir=bundle_dir,
        target_source=target_source,
        feature_tier=feature_tier,
        task_type=task_type,
        max_lag_steps=max_lag_steps,
        n_permutations=n_permutations,
        output_dir=output_dir,
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True),
)
def download_braintoken_weights(
    route: Literal["human", "monkey", "mouse", "behavior"],
) -> results.Weights:
    """Get one official BrainToken 1221 model from Hugging Face and verify SHA-256.

    Check server_status for the destination and download_bytes (2.6–3.2 GB per model).
    A complete installation is checked locally. The server uses the result immediately.
    Reading existing BrainRosetta tokens does not require a model.
    """
    from .braintoken.runtime import get_runtime

    return _execute(results.Weights, get_runtime().download_weights, route=route)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False),
)
async def server_status(run_selftest: bool = False, selftest_routes: list[str] | None = None) -> results.RuntimeStatus:
    """Check the running server version, device, weights and enabled specialist tools.

    Args:
        run_selftest: Set True to run the BrainToken reference checks across all present routes (checks exact canvas
            agreement and token ID agreement against bundled synthetic references).
        selftest_routes: Optional subset of routes (e.g. ['human', 'mouse']) to selftest.
    """
    from .braintoken.runtime import get_runtime

    result = await asyncio.to_thread(_execute, results.RuntimeStatus, get_runtime().status,
                                     run_selftest=run_selftest, selftest_routes=selftest_routes)
    enabled = {tool.name for tool in await mcp.list_tools()}
    result.optional_tools = {name: dict(enabled=name in enabled, purpose=purpose)
                             for name, purpose in OPTIONAL_TOOLS.items()}
    return result


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    parser = argparse.ArgumentParser(description="brainµ MCP server for AI Agents (Claude Code / OpenAI Codex)")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode: 'stdio' (default for local Claude Code / Codex) or 'streamable-http' (local HTTP, no built-in authentication)",
    )
    parser.add_argument("--read-only", action="store_true",
                        help="Expose only tools that do not write analysis files.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tools", nargs="+", metavar="NAME",
                           help="Expose only the named tools, including any optional tools.")
    selection.add_argument("--all-tools", action="store_true",
                           help="Expose the default and optional tools. Combine with --read-only to exclude writers.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http transport")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for streamable-http transport")
    parser.add_argument("--preload", nargs="*", default=[], help="Optional routes to preload at startup (e.g. human mouse)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--install-skill",
        action="store_true",
        help="Update brainmu-neural-analysis for detected clients or the selected client and exit.",
    )
    actions.add_argument(
        "--register-clients",
        action="store_true",
        help="Register the local MCP server and install its skill for detected clients or the selected client.",
    )
    parser.add_argument(
        "--client", choices=("codex", "claude"),
        help="Restrict installation or registration to this client, including a first-time install.",
    )
    parser.add_argument(
        "--launcher",
        default=None,
        help="Path to scripts/run_stdio.sh used with --register-clients (defaults to <PROJECT_ROOT>/scripts/run_stdio.sh)",
    )
    args = parser.parse_args(argv)

    if args.client and not (args.install_skill or args.register_clients):
        parser.error("--client requires --install-skill or --register-clients")

    if args.install_skill:
        paths = install_bundled_skill(client=args.client)
        print(json.dumps({"installed_skill": paths}, indent=2))
        return

    if args.register_clients:
        launcher = Path(args.launcher) if args.launcher else None
        info = register_agent_clients(launcher_path=launcher, client=args.client)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    requested = names if args.all_tools else names - OPTIONAL_TOOLS.keys()
    if args.tools:
        requested = set(args.tools)
        if unknown := requested - names:
            parser.error(f"Unknown tools: {sorted(unknown)}. Available: {sorted(names)}")
    if args.transport != "stdio":
        # A remote client must not inherit the server owner's personal download privileges.
        requested = requested - {"download_brainrosetta_dataset"}
    if args.read_only:
        requested = requested.intersection(t.name for t in tools if t.annotations and t.annotations.read_only_hint)
    if not requested:
        parser.error("No tools allowed by this configuration.")
    for name in names - requested:
        mcp.remove_tool(name)

    if args.preload:
        from .braintoken.runtime import get_runtime

        rt = get_runtime()
        for route in args.preload:
            rt.get_tokenizer(route)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        import uvicorn

        app = mcp.streamable_http_app(host=args.host)
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
