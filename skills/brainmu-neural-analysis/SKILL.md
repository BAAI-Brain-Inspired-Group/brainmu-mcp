---
name: brainmu-neural-analysis
description: Use brainµ MCP with BrainToken and BrainRosetta to explore neural recordings, relate representations to behavior or other modalities, compare readouts, retrieve tokens or reconstruct signals.
---

# Work from the scientific question

For a specified analysis, answer it first. For an open question, look for a relationship the available recordings could reveal. Identify what one observation represents, what varies across it and which observations are independent. Inspect the paired information before deciding what to predict, if anything.

## Find the observations

- For a saved bundle use `inspect_neural_bundle`. Set `describe=true` for coverage, gaps and normalization validity. For a saved readout, pass `features_npz_path` alone to `compare_neural_representations` to see scores and available components.
- For BrainRosetta use `search_brainrosetta_datasets`, check access and size by `uri_name` and download after local login and approval where required. Keep credentials out of chat. For local data start with `inspect_brainrosetta_dataset`. Check session coverage, splits and events. In `import_brainrosetta_session` an event row can be a fragment. Check the original trial boundaries.
- For new recordings check units, rate, clock and IDs with `get_model_contracts` and `validate_prepared_input` before `encode_neural`. Request encoder_features, prequant and decoder_features to save all five stages. Use `server_status` to check weights and optional tools. Download only missing routes.
- Use the paths returned by the server. Match by trial ID or physical time. Check residuals, gaps and shared events after `align_to_neural_windows`. Use `select_neural_tokens` for a subset. Reuse full tables by unique trial ID or unique physical intervals (1 microsecond tolerance). Check empty trials, shared tokens and the full signal interval contributing to each observation.

## Choose a comparison

Ask which variation matters to the question. Consider when a relationship appears, where it is strongest, or whether it persists within a condition or across people. Follow a difference that could distinguish plausible explanations. Once one informative contrast answers the question, give a first result before widening the search.

- To compare similarity without an outcome, use `relate_neural_representations` on a bundle, selection or saved features. It uses all supplied rows. Reserve independent data first. Prefer debiased CKA in high dimensions. Shared components inflate similarity.
- For one outcome use `compare_neural_representations` with aligned labels or scalar targets. For a panel or a BrainRosetta cohort use `run_multivariable_decoding`. Match the held-out unit to the claim. Respect original splits. Check exclusions, classes, partial windows and time coverage. For slow signals consider `gap_s` between training and test windows. For a forecast, all fitting and encoding context must precede the forecast.
- Compare single components and `+` combinations together. Use `paired_npz_paths` to name aligned numeric measurements. Keep the outcome and its derivatives out of predictors. Use `baseline` for signed differences. In a cohort put comparisons inside `cohort`.
- IDs are categorical per codebook. Mean codevec is a linear transformation of their frequencies. Pooling over all tokens loses order and position. Check the layout before attributing differences to a representation. Compare continuous states when available. Test whether window means or scales carry the relationship alone or add to a token readout. Use `window_mean`, `window_log_scale` or `side_info` for native sensors and `segment_mean`, `segment_scale`, `segment_log_scale` or `segment_stats` for archives. These cover whole encoding intervals. Log scales use log1p, nearly linear for small SI values.
- For a study-specific method use the exported arrays, masks and keys. Compare reconstructions with the encoding input. Check which windows were decoded. Preserve physical timing and spatial coordinates.

## Follow the evidence

Keep each score, control and uncertainty estimate tied to the same outcome, rows, folds, representation and layout. For regression check `r2_vs_train_mean` and MAE. Pooled correlation can reflect fold differences. Adding a feature also changes ridge regularization.

Answer with the measured effect and its scope. Before pursuing a surprising pattern, identify a competing explanation and check what would change your interpretation. Repeated stimuli, adjacent windows, recording quality or differences between people can drive an apparent association. If the data distinguish the explanations, report how. Otherwise identify the missing observation.

For continued work set `export_features=true` with `output_npz_path` or use `cohort.export_features`. Read existing scores directly. For a new summary use saved prediction keys in `observation_id` order and score only `fold >= 0`. To extend a comparison pass `features_npz_path` and `representations`. Check `prediction_source`. Changing observations or splits requires returning to the source.

Report observation counts, independent units, uncertainty, exclusions and what you explored. Separate exploratory findings from checks on untouched data. Identify which calculations came from MCP, your code or external software. Give the paths needed to continue.
