# Verify the MCP connection

[中文示例](README_CN.md)

Run from the repository root after [installation](../README.md#installation). See the [user guide](../docs/guide.md) or [中文手册](../docs/guide_CN.md) for input formats and client setup. The first check starts a local server, aligns a synthetic key log with a trial table and verifies the time boundaries. It needs no model weights.

```bash
.venv/bin/python examples/verify_mcp.py
```

<a id="representations"></a>

## Extract five representations of one EEG trial

Select the channel group containing C3 in the first half second after a motor cue. Export five representations of the same tokens with their trial and timestamps.

Use the [human weights](../docs/guide.md#weights) and the first recording from the [BrainToken EEG notebook](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/examples/01_human_eeg.ipynb). The source is S001R03 from G. Schalk's [PhysioNet EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P).

```bash
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/human_eeg.npz"; rmdir "$tmp"' EXIT
  curl -fL https://raw.githubusercontent.com/BAAI-Brain-Inspired-Group/braintoken/main/examples/data/human_eeg.npz -o "$tmp/human_eeg.npz"
  .venv/bin/python examples/verify_mcp.py --eeg "$tmp/human_eeg.npz" --output c3.npz
)
```

There are 64 channels, 1,328 samples at 160 Hz and 8 × 8 patches. Expect 1,328 tokens and 10 complete tokens covering C3 in the 500 ms after the 4.2 s cue. Each token includes neighboring channels. The script checks the eight IDs of the first token.

Use a new path for `--output`. The script saves only the selection and removes the temporary bundle. In `c3.npz`, all five arrays share the same row order. Each row retains its original `token_indices` entry and `token_times_s` interval.

| Stage | Array | Shape here | Use |
|---|---|---|---|
| Final encoder state | `encoder_features` | 10 × 1024 | Probe the contextual state before projection. |
| Before quantization | `prequant` | 10 × 64 | Check what changes during discretization. |
| Codebook indices | `ids` | 10 × 8 | Prepare token sequences for language models or compute frequencies per codebook. |
| After quantization | `codevec` | 10 × 64 | Look up and concatenate eight codebook vectors per token. |
| Final decoder state | `decoder_features` | 10 × 1024 | Probe contextual features before reconstruction in physical units. |

Use `encode_neural` with `representations=["encoder_features", "prequant", "decoder_features"]` to save all five. The default keeps IDs, codebook vectors and prequantization vectors. Each optional 1024-dimensional float32 array adds 4096 bytes per token. Pass one name or a list as `representation` to `select_neural_tokens`. All returned arrays share the same token rows.

Treat IDs as categories within each codebook. For prediction, compare representations on the same trials, splits and readout. This single trial checks selection. The model has access to the entire input window, including samples outside the query.

To compare IDs, coordinates and all four continuous representations with a separate invocation of BrainToken, use the public human weights and run both implementations on the same device.

```bash
BT=/path/to/braintoken
PYTHONPATH="$BT/src" .venv/bin/python examples/verify_mcp.py --eeg "$BT/examples/data/human_eeg.npz" --compare
```

<a id="readouts"></a>

## Compare representations on your trials

Use `compare_neural_representations` on a bundle with one window per trial and the same sensor grid throughout. For varying window sizes use `layouts=["mean"]` to pool each window independently. Pass both `targets_npz_path` and `task_type` when fitting from a bundle or selection.

| MCP argument | Array in the target NPZ |
|---|---|
| `task_type="classification"` | `labels` with one class per trial |
| `task_type="regression"` | `targets` with one numeric value per trial |

Include `trial_id` or physical `window_times_s` in the same NPZ. Add `groups` to hold out entire participants or blocks, or add integer `fold` assignments. A value of −1 makes a row eligible for training only. Overlap checks can remove it from a fold.

To read out a subset, pass the NPZ from `select_neural_tokens` as `selection_npz_path` instead of `bundle_dir`. Use `layouts=["mean"]` and include all required components when selecting. Each trial needs at least one token. The default compares all saved stages. Use `representations` to choose individual stages or join their names with `+` for a combined readout. Compare the components separately and together on the same held-out trials. On a full bundle with a fixed grid, `layouts` specifies which patch axes to keep. Use `grid` for both axes, `space` or `time` for one axis and `mean` for neither.

For archives with normalization data, select `segment_stats` to export raw `segment_mean` and `segment_scale`. The readout computes `segment_log_scale` from raw scales and combines it with means under `segment_stats`. For native sensor and behavior bundles, `side_info` combines `window_mean` and `window_log_scale`. Each can be selected separately or combined with a stage. These statistics describe the whole encoding window. Each component receives equal total variance fitted on the training fold. ID features are categorical frequencies within each codebook. Linear ridge uses a fixed penalty, by default 1.

Classification reports pooled balanced accuracy and `recall_by_class` in `classes` order. Ties receive fractional credit for recall and are counted separately from `predicted_counts`. For two classes, inspect mean within-fold ROC AUC and the number of folds containing both classes. Regression reports `r2_vs_train_mean` relative to predicting each fold’s training mean, pooled Pearson correlation and the average within folds with at least three observations and nonconstant values. An undefined correlation is null. Check `mae` and `constant_target_folds` as well. The optional new NPZ contains decision scores in `classes` order or scalar predictions under keys such as `decoder_features_space`, with NaNs on training-only rows. Decision scores are uncalibrated.
