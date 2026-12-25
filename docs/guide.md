<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/mark-dark.svg">
    <img src="images/mark-light.svg" width="32" alt="">
  </picture>
  Brainμ MCP user guide
</h1>

[Home](../README.md) · [中文手册](guide_CN.md) · [EEG example](../examples/README.md#representations) · [Agent skill](../skills/brainmu-neural-analysis/SKILL.md)

| Task | Sections |
|---|---|
| Set up the server | [Installation](#installation) · [Weights](#weights) · [Clients](#clients) · [HTTP](#http) · [Checks](#checks) |
| Prepare a recording | [Inputs and units](#inputs) · [Tool reference](#tools) · [Output files and QC](#outputs) |
| Work with tokens | [Match events](#alignment) · [Select tokens](#selection) · [fMRI](#fmri-reconstruction) |
| Use BrainRosetta | [Find and download data](#rosetta) · [Read a local archive](#reuse) |
| Analyze representations | [Similarity](#similarity) · [Prediction](#readouts) · [Saved results](#continue) · [Multiple sessions](#cohort) · [Decoding checks](#decoding) |

<a id="installation"></a>

## Installation

Brainμ MCP requires Python 3.12 or later on Linux or macOS. With `uv`, the setup script installs Python 3.12 in the project directory. Otherwise, provide a Python installation with `venv` and `ensurepip`.

Run `./scripts/setup_env.sh` to register detected Codex and Claude Code clients and install the bundled skill for the current user. Setup preserves HTTP connections, custom commands such as `python -m` and `uv run`, and arguments to the Brainμ launcher. After updating, reconnect the client and check `server_version` in `server_status()`.

- Use `--no-register` to install dependencies without registering clients or installing the skill.
- Use `--reinstall` to rebuild an older environment, including one using Python below 3.12.
- Use `--torch-index-url` to select a PyTorch index. On Linux x86-64 without a visible NVIDIA GPU, setup selects CPU PyTorch wheels.
- Add `--vision` for the optional image, text and video dependencies.

<a id="weights"></a>

### BrainToken 1221 weights

Choose the route you need from the [BrainToken 1221 collection](https://huggingface.co/collections/baai-brain/braintoken-1221-6b267adf9fb1ac3abf066658). The server includes inference code. [BrainToken examples](https://github.com/BAAI-Brain-Inspired-Group/braintoken/tree/main/examples) provide sample recordings.

| Route | Model repository | Local subdirectory |
|---|---|---|
| Human | [baai-brain/braintoken-1221-human](https://huggingface.co/baai-brain/braintoken-1221-human) | `human/` |
| Macaque | [baai-brain/braintoken-1221-monkey](https://huggingface.co/baai-brain/braintoken-1221-monkey) | `monkey/` |
| Mouse | [baai-brain/braintoken-1221-mouse](https://huggingface.co/baai-brain/braintoken-1221-mouse) | `mouse/` |
| Behavior and physiology | [baai-brain/braintoken-1221-behavior](https://huggingface.co/baai-brain/braintoken-1221-behavior) | `behavior/` |

For new recordings, call `server_status()` to check the destination, availability and download size. Use `download_braintoken_weights(route=...)` with `human`, `monkey`, `mouse` or `behavior`. The tool fetches one pinned configuration and model (2.6–3.2 GB) and verifies SHA-256. Calling it again verifies the local files. The running server can use them immediately. If the Hub transfer stalls on your network, set `HF_HUB_DISABLE_XET=1` in the server environment, restart and retry. Reading tokens and code vectors from a BrainRosetta archive needs no model download.

Keep `config.json` and `model.safetensors` together. Use a separate folder for a legacy set of `ema.safetensors`, `encoding_spec.json` and `COMPLETE.json`. The loader checks the configuration and weight digest. See the [offline instructions](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/docs/usage.md#offline-use).

- The server looks for the parent directory in `BRAINMU_WEIGHTS_DIR`, then `BRAINTOKEN_WEIGHTS`, then [the project configuration](../configs/default_assets.toml). New installations use `~/.cache/braintoken/weights`. An existing `assets/weights` directory takes precedence over this default. A tool's `route_override` points directly to one model directory.
- Check `server_status()` for resolved paths and any missing files. Use `server_status(run_selftest=true, selftest_routes=["human"])` to compare with reference inputs and IDs. For a direct same-device comparison, run the [EEG example](../examples/README.md#representations) with `--compare`.
- `BRAINMU_DEVICE` defaults to `auto`. Set it to `cpu` or `cuda:0` to choose a device. `BRAINMU_MAX_RESIDENT_ROUTES=1` limits loaded models. For vision, `so400m` and `large` require local weights in `BRAINMU_SIGLIP_DIR` and `BRAINMU_SIGLIP_LIGHT_DIR` respectively. With `auto` the server prefers local weights and can download the configured fallback. An explicit `hf-hub:` ID selects that repository.

<a id="clients"></a>

## Connect a client

For manual registration, use an absolute launcher path on the machine running the client. For a custom weights directory, set `BRAINTOKEN_WEIGHTS` in the server environment. Use the command for your client.

```bash
codex mcp add brainmu -- /path/to/brainmu-mcp/scripts/run_stdio.sh
codex mcp list
```

For long calls, adjust the existing block in `~/.codex/config.toml` and start a new session.

```toml
[mcp_servers.brainmu]
command = "/path/to/brainmu-mcp/scripts/run_stdio.sh"
startup_timeout_sec = 60
tool_timeout_sec = 3900
supports_parallel_tool_calls = false
```

For Claude Code, check the connection with `/mcp` after registration.

```bash
claude mcp add --scope user brainmu -- /path/to/brainmu-mcp/scripts/run_stdio.sh
```

Clients with JSON configuration can use the following entry.

```json
{
  "mcpServers": {
    "brainmu": {
      "type": "stdio",
      "command": "/path/to/brainmu-mcp/scripts/run_stdio.sh"
    }
  }
}
```

The server exposes the [usage guide](../skills/brainmu-neural-analysis/SKILL.md) through `brainmu://skill/brainmu-neural-analysis` and `brainmu_analysis_workflow`. Run `.venv/bin/brainmu-mcp --install-skill` to refresh detected clients. Add `--client codex` or `--client claude` to update a single client. The same option works with `--register-clients` and `scripts/setup_env.sh`.

### Choose the tools available to a client

The 17 default stdio tools cover recording and archive inputs, BrainToken, alignment, selection, reconstruction and analysis. Check `server_status.optional_tools` for the purpose and availability of the seven specialized workflows. Use `--all-tools` to enable every specialized workflow or `--tools` to name an exact set, including optional tools.

Use `--read-only` to expose only tools that leave analysis files unchanged. For stdio and HTTP, this restriction applies after tool selection. The server process keeps its operating system permissions. Catalog search contacts BrainRosetta.

<a id="http"></a>

### Local HTTP server

For a long-lived process, start the server in one terminal and connect from another. Paths refer to the server's filesystem. Keep the endpoint on loopback for local use. The server has no built-in authentication. HTTP omits the account-based dataset downloader, leaving 16 default tools. To load the human model at startup, download its weights first and add `--preload human`.

```bash
.venv/bin/brainmu-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

In a second terminal, run the command for your client.

```bash
codex mcp add brainmu --url http://127.0.0.1:8765/mcp
claude mcp add --scope user --transport http brainmu http://127.0.0.1:8765/mcp
```

<a id="inputs"></a>

## Supported inputs

Use `get_model_contracts(entry=...)` for exact NPZ fields. Prepare dataset-specific files such as BIDS event tables, NWB and NIfTI with the corresponding reader. Keep units, source clocks and original channel order.

| Entry | Input |
|---|---|
| `human/eeg`, `human/ieeg` | Volts, 128–1024 Hz. Human iEEG also accepts `ieeg_au`. |
| `human/meg` | Magnetometers and axial gradiometers in T, planar gradiometers in T/m. Three slots per location, 300–1200 Hz. |
| `human/fnirs` | HbO and HbR in M paired by optode location, 4–10 Hz. |
| `human/fmri_dynamic`, `human/fmri_static` | Registered MNI 2 mm RAS grid, 97 × 115 × 97. |
| `monkey/eeg`, `monkey/ieeg` | Volts, 128–1024 Hz. |
| `monkey/spike` | `spike_count` or `spike_rate` with `bin_size_s`, 5–60 Hz. |
| `monkey/calcium` | Inferred `event` magnitudes only, 1–30 Hz. |
| `monkey/fmri_dynamic`, `monkey/fmri_static` | Registered MEBRAIN 1 mm RAS grid, 102 × 102 × 102. |
| `mouse/eeg` | Volts. Multiple channels split into single-row blocks. |
| `mouse/calcium` | `dff` and `event` paired by cell name, 1–30 Hz. |
| `mouse/spike` | `spike_count` with `bin_size_s`, 5–60 Hz. |
| `behavior/continuous` | One variable per input. List accepted names with `include_behavior_vocab=true`. |

<a id="tools"></a>

## Tool reference

**Default tools (stdio)**

| Tool | Result |
|---|---|
| `server_status` | Server version, active device, model paths, download sizes and optional route checks |
| `download_braintoken_weights` | Download or verify one BrainToken model |
| `get_model_contracts` | Required fields, units, rates and supported variables |
| `validate_prepared_input` | CPU validation and diagnostics before encoding |
| `encode_neural` | A NeuralBundle with token IDs, representations and either physical intervals or trial order |
| `search_brainrosetta_datasets` | Public catalog, access requirements and dataset readiness |
| `download_brainrosetta_dataset` | Local stdio download and inventory of v1 archives |
| `inspect_brainrosetta_dataset` | Local catalog, session IDs, samples and available events |
| `import_brainrosetta_session` | Existing tokens grouped by sample or event |
| `inspect_neural_bundle` | Saved token and window features, trial IDs, clock and normalization scope |
| `align_to_neural_windows` | Source row ranges, matched events or per-window means |
| `select_neural_tokens` | Tokens selected by trial, time, sensor or voxel mask |
| `decode_and_qc` | Reconstruction and signal quality metrics for selected windows |
| `reconstruct_fmri` | BOLD from paired dynamic and static token IDs |
| `relate_neural_representations` | Pairwise similarity of representations, normalization statistics and paired measurements |
| [`compare_neural_representations`](../examples/README.md#readouts) | Single-target readouts on bundles, selections or saved features with optional paired predictors |
| `run_multivariable_decoding` | Multi-target or cohort decoding with matched controls |

**Optional tools**

| Tool | Result |
|---|---|
| `assess_and_preprocess_signal` | Voltage quality, valid sample masks and filtered signal |
| `run_standard_neuro_analysis` | Stage power relative to baseline and band envelopes |
| `summarize_neural_bundle` | Channel anomalies and representation changes |
| `analyze_neural_probe` | Lag curves and circular time-shift controls |
| `encode_visual_siglip` | Image or video features on a shared clock |
| `analyze_latent_trajectories` | Trajectories, Procrustes alignment and representational similarity |
| `interpret_task_representations` | Channel-group associations, token clusters and representative windows |

<a id="outputs"></a>

## Read the output files

Read `structuredContent` or parse the JSON text once. A failed tool call sets `isError`. Input validation returns a diagnostic even for invalid data. Check `status` and correct any errors before encoding.

Encoding and import return `bundle_dir` and an inventory. To resume, call `inspect_neural_bundle` on that directory. Choose from `token_representations` for individual tokens and `window_features` for window averages. With `describe=true`, check `description.channel_names` and `region_labels` for the exact labels used in selection. Inspect `clock_source`, `has_trial_ids` and `normalization` before joining other data. With a trial-order clock, use trial IDs for matching.

For voltage preprocessing with `assess_and_preprocess_signal`, specify `unit` or `input_unit` as `V` or `uV`. For voltage input, `encode_neural` expects volts. Preprocessing writes `brainmu_clean_input.npz` for encoding, preserving the source signal in volts with invalid observations marked NaN. Use `clean_neuro_signal.npz` for filtered, rereferenced spectral baselines. Earlier versions used the denoised waveform for both. To use the current convention, start from the original recording.

The optional `run_standard_neuro_analysis` uses valid samples and complete, clean spectral frames. Set `baseline_window_s=[start, end]` in seconds from recording start, end excluded. With stages, the default baseline is the first stage. Repeated labels retain individual `blocks` and a pooled summary.

Use either `data` for one signal group or `groups` with `data_<group>` arrays. All groups must cover the same duration within one microsecond, even at different sampling rates.

Encode into a new or empty directory. Continuous inputs are processed in batches. Preserve trial boundaries for pre-sliced inputs. Allow space in `TMPDIR` for expanded NPZ members and staging. Wait for `manifest.json` before reading results.

- `manifest.json` identifies the model, rate, geometry and available features. `encode_seconds` includes validation, model loading and output. The finite fraction uses all points. The p99 diagnostic reports its sampling stride.
- `tokens_and_side.npz` contains `ids_flat [N,8]`, `coordinates_flat`, `token_times_s_flat` and `window_times_s [W,2]`. Where available, `physical_scale` and `physical_offset` restore physical units.
- Align targets using `window_times_s`. When resampling reads outside a window, `window_source_times_s` records the extended intervals. Cross-validation excludes training rows sharing this input with test rows. See `shared_context_purged` in each fold. Re-encode older resampled recordings and rebuild their selections and readouts to apply this check.
- To extract window statistics alongside tokens, pass `representation=["ids", "side_info"]` to `select_neural_tokens`. See [combining representations](../examples/README.md#readouts).
- `window_prequant_mean.npy` and `window_codevec_mean.npy` contain 64-dimensional window means. Request `encoder_features` or `decoder_features` to save the corresponding final 1024-dimensional states and `window_encoder_mean.npy` or `window_decoder_mean.npy`. Use `np.load(path, mmap_mode="r")` on large `<representation>_flat.npy` files. See [the five representations](../examples/README.md#representations).

For full signal reconstruction set `save_reconstructed_physical=true` and `max_eval_windows` to the bundle's `n_windows`. By default `decode_and_qc` samples up to eight windows. Check `all_windows_decoded` before comparing two recordings. The output contains `window_<index>` arrays with NaN padding, their `evaluated_windows` indices, `window_times_s` and `total_windows`. Match observed samples on the original clock.

For physical correlations, `qc_metrics.physical_domain.n_channel_windows` counts channel–window pairs across all slots. Each pair needs at least nine valid samples and variation in both traces. When available, `qc_metrics.spectral_band_error_over_input` divides reconstruction error power by input power within each band of the normalized signal. Smaller ratios indicate less relative error.

QC checks the reference input against `source_sha256`. Verify the source manually for older bundles without a fingerprint. Physical exports include sampling rate, units, channel information and, when available, `reference_<index>` on the reconstruction grid.

For contiguous windows at the native rate, width is rounded to whole samples. The last window may be shorter. Use the measured timestamps and `t_end_s` when available.

Choose `window_s` to cover the interval relevant to the question and check the model’s training range. Use `stride_s` for the step. Check `effective_window_s`, `effective_stride_s`, `n_partial_windows` and the per-window `window_partial` mask. If a short tail changes the grid, default readouts use `mean` and return `layout_notice`. Retaining spatial or temporal positions requires matching grids. For strict window-by-window reproducibility set `batch_strict_repro=true`.

<a id="alignment"></a>

## Align trials and events

Use seconds and half-open intervals `[start,end)`. A continuous grid can include increasing `timestamps_s [T]`. Fractional edges use linear interpolation. Provide `t_end_s` for the measured exclusive edge of the last sample, otherwise the server estimates one more period. Split a recording at clock resets. For grid gaps longer than 1.5 sampling periods, split the input or insert missing values on the time axis.

Pass either a bundle or a trials NPZ to `align_to_neural_windows`. Each trial needs a unique `trial_id`, `onset_s` and positive `duration_s` unless `trial_window_s` supplies relative bounds. Repeated presentations may share a `stimulus_id`. Preserve stimulus class and identifier as separate source columns.

| Sample NPZ fields | Output |
|---|---|
| `timestamps_s` | Source row ranges for each trial or window |
| Plus numeric `values [N]` or `[N,D]` | Mean `targets`, NaN for empty windows |
| Plus unique `event_id [N]` and optional values | All discrete events including ties. Check `unmatched_events` and `shared_events`. |

Use `lo, hi = z["sample_ranges"][i]` to slice source rows or `event_times_s[lo:hi]`. Subtract the mapped trial onset for reaction times. Keep trials with zero `sample_counts`. Read the scalar clock description with `z["clock_json"].item()`.

Alignment, vision and selection accept `sync_points_s` pairs of source and reference seconds. Omit them for a common clock. One pair corrects offset. Two or more fit drift. With at least three, check the residual against `max_residual_s` (default 0.01 s). Inspect `extrapolated_points` outside the anchors.

<a id="selection"></a>

### How do I retrieve one trial?

Use `select_neural_tokens` on an existing bundle without loading weights. With a trial table, `trial_match="auto"` uses trial IDs when the bundle includes them and time otherwise. Use `"id"` to require IDs or `"time"` to match different trial tables on a shared physical clock.

- `time_range_s` uses absolute neural time. `trial_window_s` is relative to each mapped onset. Choose `time_mode="overlap"` for any intersection, `"contained"` for complete coverage or `"center"` for midpoint membership. Analysis stages use seconds from the first window start.
- Filter on `trial_ids`. For pre-sliced input use `trial_id [W]` and `window_times_s [W,2]` to preserve the clock. Each interval must match the window duration. A shared token occupies one output row. Read local rows via `trial_offsets` and `trial_token_indices`. Use `token_indices` for original indices. Check `empty_trials`.
- `channels` matches observed channels by name. `regions` matches supplied `channel_regions`. Encode `channel_xyz [C,3]` with `space` and `xyz_unit` (m, cm or mm). For multiple groups add the group suffix, for example `channel_xyz_mag`. Sensor locations describe acquisition geometry.
- For a grid token use `np.unpackbits(z["token_sensor_bits"], axis=1, bitorder="big")`. For channels in that patch the index is `channel_slots * patch_shape[0] + channel_rows % patch_shape[0]`. The bit marks at least one observed sample. A patch can cover several channels. For a uniform native clock convert seconds back to samples using the original rate and origin. With measured timestamps use the recorded clock.
- Select `ids` or an available `encoder_features`, `prequant`, `codevec` or `decoder_features` representation. Write to a new NPZ path. Older bundles may require re-encoding to provide spatial metadata.

<a id="fmri-reconstruction"></a>

### How do I handle fMRI?

Use one registered recording per input. Check the grid and repetition time `tr_s`. For a slice-time-corrected scan, copy the matching BOLD sidecar's `StartTime` into the NPZ as `t_start_s` or `StartTime`. Frame i has reference time `t_start_s + i * tr_s`. Keep the nominal acquisition clock separate. The output field `time_origin_source` records which value was used. Missing origins default to zero with a warning. Use the same source for dynamic and static encoding. Omit `window_s` and `stride_s`. Both routes use statistics of the full scan, so trials from one run share normalization.

- **Complete run.** Supply `run [T,X,Y,Z]` and `template_mask`. Dynamic windows pair consecutive frames from frame zero, with a possible final single frame. To encode selected frames provide integer `frame_pairs [W,2]` with half-open ranges of length one or two. Changing the grouping can change IDs and frame differences. For comparisons, encode once and select by trial afterwards. Static codes cover the full run.
- **Indexed excerpt.** Use `frames [K,X,Y,Z]`, strictly increasing zero-based `frame_indices`, original `n_frames`, `brain_mask`, `mean_volume`, `std_volume`, `std_floor`, `global_mean`, `global_std` and `tr_s`. Use the full-run maps and scalars. Fitting them to two frames changes the inputs. Gaps split dynamic windows.
- **ROI selection.** Include `space` and the voxel-to-world `affine` in mm at encoding. In a BIDS name such as `space-MNI152NLin6Asym_res-2`, the space is `MNI152NLin6Asym`. The resolution has its own field. Optional `template_affine` verifies the template grid. Supply `roi_npz_path` with a binary `roi_mask [X,Y,Z]` on the source grid, matching `space` and `affine`. An optional `support_npz_path` restricts the comparison mask. Inspect `frame_pairs`, `voxel_bounds`, `roi_voxel_count` and `valid_voxel_count`. Overlapping patches can mix tissue inside and outside the ROI. Time filters apply to dynamic tokens only. Choose any hemodynamic delay explicitly.
- **Reconstruction.** Pass matching `dynamic_bundle_dir`, `static_bundle_dir` and a new `output_npz_path` to `reconstruct_fmri`. The server verifies source, weights, clock, mask, geometry and exact coverage. Static maps restore the intensity scale. `volume_placement` maps canvas destination slices to the original source grid. A full run returns `run` and `brain_mask`. An excerpt returns observed `frames`, `frame_indices` and `n_frames`. Both retain the actual `frame_pairs`. Use `output_key` and `output_shape` for the saved array. `run_shape` describes the original scan.
- **Archive samples.** For a local BrainRosetta sample supply `dataset_dir`, `session_id` and `sample_id`. Outputs are `cropped_run`, `frame_times_s` and `patch_mask`. Voxel analysis needs the source mask and affine. Check overlapping samples and gaps before concatenation.

<a id="archive"></a>

<a id="rosetta"></a>

## Find a BrainRosetta dataset

Use `search_brainrosetta_datasets(query=...)` to find a dataset. Pass its `uri_name` alone to the same tool to check `data_ready`, license, reported bytes and the preview. Open Access still requires login for downloads. For Request Access, apply on the dataset page and wait for approval.

Setup includes the [official downloader](https://pypi.org/project/brainrosetta-downloader/). Register at [BrainRosetta](https://brainrosetta.baai.ac.cn/home), open **View Access Key** and log in once in a local Bash terminal at the repository root. The client stores credentials in `~/.brainrosetta/config.json`. Keep them out of chat and MCP arguments.

```bash
(
  umask 077
  .venv/bin/python -c 'from getpass import getpass; from brainrosetta_downloader.sdk import login; login(getpass("BrainRosetta AK: "), getpass("BrainRosetta SK: "))'
)
```

With local stdio, call `download_brainrosetta_dataset(uri_name=..., output_dir=...)` with a new directory. The tool uses the local account, downloads the complete dataset and returns `archives[].dataset_dir`. Each v1 directory is checked for session metadata, a matching codebook and nonempty shards. Some datasets contain multiple archives. Other formats, including HDF5, get a file inventory only. If the transfer may exceed an hour or the client timeout, activate the environment and run `datasets[0].download_command` from `search_brainrosetta_datasets(uri_name=...)` for a ready dataset. The account-based tool is disabled over HTTP.

The catalog and file transfers use different hosts. If you use a proxy, check both `HTTPS_PROXY` and `HTTP_PROXY` in the server environment. The official transfer helper can fetch files over HTTP. Use a trusted network and proxy.

For keyword searches, `total` counts name, URI and profile matches. `catalog_total` gives the platform count. Completed downloads survive manifest validation failures. Check `warnings` and the verified `archives` list. A failed transfer reports where any partial files were retained.

<a id="reuse"></a>

### How do I reuse a BrainRosetta archive?

1. Call `inspect_brainrosetta_dataset` on the `neurotoken_dataset_v1` directory. Page through `local_session_ids` with `next_local_offset`. The full catalog has its own `next_offset`. Inspect a `session_id` for sample quality, event values, durations, modality and split names.
2. Import a session into an empty directory. Select `modality` for multimodal data. The default creates a window for each valid sample. With `event_type` each row refers to one event entry in one sample. A single experimental event can span several rows. Check `incomplete_windows` and the per-window `window_incomplete` mask. Cohort scoring excludes incomplete event windows. Check the original timing before counting trials.
3. Use `event_targets_npz_path` for aligned targets. Choose `target_kind="classification"` for categories or `"regression"` for continuous numeric values. Match different event types by source sample and event identity. Check missing observations on each side.
4. Retrieve `ids` and `codevec` on CPU. Where available, request `segment_stats` with `select_neural_tokens`. Use `segment_indices` to index `segment_mean`, `segment_scale`, `segment_channel_valid` and `segment_times_s` for each token. Statistics cover the full encoding segment even when selecting a shorter interval.

<a id="similarity"></a>

## Explore similarity without an outcome

Use `inspect_neural_bundle(describe=true)` to check durations, gaps, token counts and normalization coverage. Pass the bundle directory, a selection NPZ or a readout with exported features to `relate_neural_representations` as `source_path`. List at least two components or combinations in `representations`. The same names and `paired_npz_paths` work for prediction below. For a saved readout with several windows choose `feature_window`.

Use the numeric output of `align_to_neural_windows` or the `paired_npz_path` returned by `encode_visual_siglip` with `align_to_bundle`. Resolve empty windows first. The trajectory tool also accepts these files.

Linear CKA compares centered similarities. Spearman RSA compares the ranks of pairwise squared distances. Each observation contributes mean token vectors or per-codebook ID frequencies. Other columns are standardized, with missing statistics filled at the mean. Combined blocks receive equal total variance. These descriptive scores use every supplied row, including any test rows. Shared components, high dimensions and repeated observations can inflate similarity. Reserve independent data before exploring.

When dimensions outnumber observations, independent inputs can have high linear CKA. For a pair of external measurements, `scope` identifies that the comparison only uses those measurements. Prefer `debiased_linear_cka` in high dimensions. This U-centered estimate can be negative. Degenerate kernels give `null`.

<a id="readouts"></a>

## Compare representations on the same trials

1. Use [compare_neural_representations](../examples/README.md#readouts) with `bundle_dir` for a whole bundle. For a subset, export the stages and statistics together with `select_neural_tokens`. Pass its output as `selection_npz_path` instead. A selection pools tokens per trial or source window. Resolve empty trials before fitting. Use `layouts=["mean"]` for a selection. A full bundle with a fixed grid also supports `grid`, `space` and `time`.
2. Pass both `targets_npz_path` and `task_type`. Use `"classification"` for a file with `labels` or `"regression"` for a file with one column of `targets`. Include trial IDs or physical intervals in that NPZ, along with any `groups` or `fold` assignments. A selection can reuse a larger table by unique trial ID or, on a shared physical clock, by unique intervals with a one-microsecond tolerance at each end. Check every supplied key. Use `recording_ids` for separate clocks. When the only source splits in an event import are `train` and `test`, the target file assigns training rows −1 and held-out rows 0. Check `event_target_split` for other split names.
3. List individual representations and their combinations in the same call. Use `+` to combine components. Each nonconstant component receives equal total training variance. A joint statistic combines the two columns per channel into one component. Separate names give each statistic its own weight.
4. For additional predictors, use `paired_npz_paths` to map names to separate files from `align_to_neural_windows` or matching NPZ tables with numeric `targets [rows, features]`. Use those names in the same expressions. Keep the outcome and any information unavailable at prediction time out of these files.
5. Read the held-out predictions, `fold` and `fold_train` in the optional output NPZ. Training excludes shared time and shared encoding contexts. Check `encoding_context` on imports and the number of excluded rows in each fold. A short token query can use signal outside the requested interval.

For classification, read `recall_by_class` in `classes` order. Tied predictions receive fractional credit.

For continuous recordings, `gap_s` excludes nearby training windows on the same physical clock. Regression uses `r2_vs_train_mean`, one minus pooled test squared error divided by the squared error of predicting each fold’s training mean. Zero ties the reference, negative values are worse and a zero denominator yields `null`. Check `mae`, pooled `pearson_r` and `mean_fold_r` together. Fold means can drive pooled correlation. Adding a block changes ridge regularization. Check sensitivity to `alpha` and confirm selected comparisons on independent data.

| Source | Statistic to export | Individual readouts | Joint readout |
|---|---|---|---|
| Native sensor or behavior windows | `side_info` | `window_mean`, `window_log_scale` | `side_info` |
| Archived encoding segments, when present | `segment_stats` | `segment_mean`, `segment_scale`, `segment_log_scale` | `segment_stats` |

A joint readout uses means and log scales. The log transform is `log1p(abs(scale))`. For scales much smaller than one this is close to the absolute scale. For each observation, average each channel over distinct contributing contexts with valid data, applying the transform before averaging. These are whole-context measurements. The selection retains source indices, values and masks for other aggregation methods.

For sensor grids choose which axes to retain using `grid`, `space`, `time` or `mean`. Varying coverage and selections support `mean`. Each token has equal weight. IDs are categorical within each codebook. The mean code vector is a linear transformation of the ID frequencies for the same tokens.

<a id="continue"></a>

### How do I continue from a readout?

- **Save once.** For a continuing analysis set `export_features=true` and supply `output_npz_path` for a single comparison, or set `cohort.export_features=true` for multiple sessions. The same prediction file stores pre-fit components, including sparse ID frequencies. Single comparisons export the `mean` layout. A joint normalization block also exposes the means and log scales separately.
- Pass a prediction NPZ as `features_npz_path` alone to `compare_neural_representations` to inspect saved scores, prediction keys and available components by window. This also works for files saved without features.
- For a new summary, check the metric, aggregation and prediction kind in `readout_json`. Features, labels or targets and predictions follow `observation_id`. Score only rows with `fold >= 0`. For older files, check `prediction_alignment` first. Older cohort predictions follow test-fold order.
- To extend a comparison with saved features, add `representations` and choose `feature_window` if there are several. Use `baseline` for signed differences (score minus baseline, lower MAE is better). On the same observations and folds, it reuses matching predictions (`prediction_source="saved"`) and fits new expressions (`"fit"`). A changed outcome or ridge penalty requires a new fit. The tool refits from saved features for files without prediction checks and cohort fits made before 0.5.0rc2, when small physical units could affect column selection. For cohort classification, check per-person balanced accuracy in `by_subject` or the individual test folds. Only people with every class in the test set have a score.
- To replace the outcome, supply `task_type` and `targets_npz_path` with `labels` or numeric `targets`. For additional predictors use `paired_npz_paths` with numeric `targets`. Match each saved `observation_id` exactly once, in any order. For a single bundle, new predictors can also use the original trial IDs or physical window times.
- The tool rejects a selected predictor if its recorded source is the outcome file. Check for copies and variables derived from the outcome yourself.
- **Use another method.** Read `feature_info_json` for array names, shapes and storage formats. Use `train_rows_i` and `test_rows_i` for fold index `i` starting at zero. Fit imputation and scaling on training rows only. Check `rows_sha256`, `folds_sha256` and `target_sha256` alongside the source, timing and method when comparing runs.

<a id="cohort"></a>

## Compare sessions

Use `inspect_brainrosetta_dataset` with `event_type` to check label counts after sample QC by person, session, split and modality. Page through local sessions and check `omitted_entries`. One stimulus can span several archive entries.

For classification across sessions pass the archive directory as `dataset_dir` to `run_multivariable_decoding` with `cohort`. Supply `session_ids` for a local subset. Choose `event_type` for event labels or `subject_label` for one average feature vector and prediction per person. Choose the split by the unit that should be new at test time.

| Scheme | Split | Balanced accuracy |
|---|---|---|
| `original` | Exact source splits | Pool held-out predictions |
| `within_subject` | Train and test within each person across sessions | Average per-person scores |
| `cross_subject` | Hold out one person at a time | Average per-person scores |
| `subject` | Regroup by person, up to five folds | Pool held-out predictions |
| `session` | Regroup by session, allowing the same person in different folds | Pool held-out predictions |

The first three schemes use `train_split="train"` by default and require the complete test split name. A session cannot appear on both sides. The last two schemes recompute folds using all selected valid observations.

For subject labels use `original` or `subject`. For event-aligned comparisons set `windows_s` to named intervals relative to event onset. Check `timing` for coverage beyond the event and the requested window. `time_mode="contained"` restricts tokens. Their encoding context can extend past the selected interval.

Compare `validation.observations_sha256` and `validation.folds_sha256` across runs to check matching observations and assignments. Review `features`, `sampling_unit`, exclusions and `prediction_alignment` before interpreting differences. `subject_summary` gives equal weight to each person whose held-out rows include every class and reports how many qualify. `report_path` and `predictions_path` locate the report and held-out predictions.

For paired controls provide `clean_npz_path` and optional `cohort.control_dir` directories with one `<session_id>.npz` per session. Each file needs `session_id`, `data [C,T]`, `fs`, `channel_names` and `timestamps_s` or `t_start_s` on the event clock. Use volts for EEG. Match channels by name. Auxiliary signals may have their own rates.

Set `cohort.representations` to compare `ids`, `codevec`, the archive statistics above, spatial features and paired controls individually or joined with `+`. Check channel order, units and validity. Single-bundle ridge centers token blocks and scales their total variance. Cohort ridge standardizes individual columns before balancing the blocks. Compare components within the same analysis.

- With default settings, `mean` and `frequency` summarize code vectors and ID frequencies. `spatial` and `spatiotemporal` use location blocks and equal `time_bins`.
- `bandpower` uses log power with edges at 1, 4, 8, 13, 30 and 45 Hz, Welch windows up to two seconds and 50% overlap. Missing channels use the same-window median per band. `temporal` uses ten centered time-bin means per auxiliary channel.
- The class-balanced ridge classifier uses fixed `alpha=1`. Training folds determine feature filtering and scaling. All representations share splits. Read `multivariable_decoding_report.json` for exclusions and scores. `predictions.npz` stores labels and IDs once. Use each window’s `prediction_keys` for predictions and `source_observation_row` to match source entries to observations.

<a id="decoding"></a>

### How do I check single-bundle decoding?

Include target `window_times_s [W,2]` for row-wise validation within one microsecond. When present, `trial_id` must agree with the stored trial order. Check `target_alignment` for the keys used. Supply at least one key. Trial order requires unique IDs and provides no physical lag estimates. Check `windows_without_frames` for video gaps. Use `groups` for held-out trials, people or blocks and `recording_ids` for independent clocks. With recording IDs alone the split holds out recordings. With neither, it uses contiguous time blocks.

A predefined `fold` replaces `groups`. For circular controls each recording needs at least two observations per supplied fold, including the training-only set. For an unshifted readout use `compare_neural_representations`.

Inspect `cross_validation.folds` and `folds_missing_training_classes`. Scaling and dimensionality reduction use training data only. `temporal_lag_details` reports center-to-center offsets within recordings. Positive lags place the neural window first.

Single-bundle `run_multivariable_decoding` reports map feature names to display labels in `feature_tiers`. To read a target's prequantization score from its `feature_ladder`, use `scores[report["feature_tiers"]["prequant"]]`. Earlier reports called this projection `Encoder (64d)`. Check `primary_tier` to see whether the primary score includes signal statistics.

For single-target probes `block_cv_ridge_metric` reports Pearson r for scalar targets or mean cosine similarity for vectors. `block_cv_ridge_r2` replaces the former PC1 score with mean R² across varying original coordinates. Multivariable regression averages Pearson r across coordinates. Recompute historical comparisons under one version. Residual CKA describes association after linear adjustment. A fully explained factor has a null entry in `descriptive_similarity.residual_cka`.

<a id="checks"></a>

## Reproduce the checks

Install the project with the `test` extra. Check the code with `python -m ruff check src tests scripts examples`. Run `python -m pytest tests vendor/inference/tests -q` and `python examples/verify_mcp.py`. These checks run on CPU without weights. With all four routes configured, `.venv/bin/python tests/test_formal_4routes.py` also checks model inference over MCP.

From a Git checkout, `python scripts/package_release.py` builds a source archive from the public files in `HEAD` and prints its SHA-256 digest.
