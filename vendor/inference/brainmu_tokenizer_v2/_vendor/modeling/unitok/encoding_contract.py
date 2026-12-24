"""Allocation-free inference contract, shared by export and independent load."""
from __future__ import annotations

import math

from brainmu_tokenizer_v2._vendor.data.registry import registry
from .inference_precision import encode_precision_policy
from .slot_policy import SLOT_ASSET_CONTRACT, slot_encoding_spec
from .fmri_policy import FMRI_STATS_ASSET_CONTRACT, static_context_spec

# v11 uses tokenizer_architecture_v3 blocks and window_norm_v1 inputs.
ASSET_CONTRACT = "tokenizer_asset_v11"
ASSET_CONTRACT_V8 = "tokenizer_asset_v8"
CHECKPOINT_CONTRACT = "tokenizer_checkpoint_v5"
ASSET_CONTRACT_V7 = "tokenizer_asset_v7"
ASSET_CONTRACT_V6 = "tokenizer_asset_v6"
ASSET_CONTRACT_V5 = "tokenizer_asset_v5"
PUBLIC_ENCODE_PRECISION_CONTRACT = "cnn_tokens_fp32_v2"
PUBLIC_ENCODE_PRECISION_CONTRACT_V1 = "cnn_tokens_fp32_v1"

# Every identity a consumer can meet. Producers write the live value; consumers
# refuse every other value explicitly instead of upgrading it in place.
ASSET_CONTRACTS = (ASSET_CONTRACT_V5, ASSET_CONTRACT_V6, ASSET_CONTRACT_V7, ASSET_CONTRACT_V8,
                   SLOT_ASSET_CONTRACT, FMRI_STATS_ASSET_CONTRACT, ASSET_CONTRACT)
# Contracts the public loader accepts (v8 family + v11); v5-v7 need a precision reexport.
LOADABLE_ASSET_CONTRACTS = (ASSET_CONTRACT_V8, SLOT_ASSET_CONTRACT, FMRI_STATS_ASSET_CONTRACT,
                            ASSET_CONTRACT)
CHECKPOINT_CONTRACTS = ("tokenizer_checkpoint_v4", CHECKPOINT_CONTRACT)
CONTRACT_IDS = dict(asset=ASSET_CONTRACT, asset_supported=ASSET_CONTRACTS,
                    checkpoint=CHECKPOINT_CONTRACT, checkpoint_supported=CHECKPOINT_CONTRACTS,
                    checkpoint_legacy_action="explicit_reviewed_rewarmstart_only",
                    legacy_asset_action="reviewed_precision_reexport_only",
                    public_encode_precision=PUBLIC_ENCODE_PRECISION_CONTRACT,
                    precision_reexport="tokenizer_precision_reexport_v2")

TRANSFORMER_DEPTH = 24
WINDOW_NORM_POLICY = "window_norm_v1"
FMRI_NORMALIZATION = "s1_volume_statistics_unchanged"
# Per-window statistics used to recover amplitude.
WINDOW_SAMPLE_FIELDS = ("window_mean", "window_row_std", "window_scale", "window_row_valid",
                        "window_group_scale", "window_group_floor")
_ARCHITECTURE_KEYS = ("contract", "entry_modes", "qk_norm", "layerscale_init", "depth_scaled_init")
# Preserve legacy normalization settings to reproduce pre-v11 asset metadata.
_PRE_V11_NORMALIZE = {('mouse/calcium', None): 'scale_only', ('mouse/calcium', 'dff'): 'scale_only',
                      ('monkey/calcium', None): 'scale_only'}


def _pre_v11_entry(e):
    """``e`` with the legacy ``normalize`` values that every pre-v11 document records."""
    from dataclasses import replace
    top = _PRE_V11_NORMALIZE.get((e.key, None), e.normalize)
    slots = tuple(replace(s, normalize=_PRE_V11_NORMALIZE.get((e.key, s.name), s.normalize))
                  for s in e.slots)
    if top == e.normalize and slots == tuple(e.slots):
        return e
    return replace(e, normalize=top, slots=slots)


def rope_axes(entry):
    """Expand registry shorthand by layout, never by base count alone."""
    bases = tuple(float(v) for v in entry.rope_base)
    if not bases or not all(math.isfinite(v) and v > 0 for v in bases):
        raise ValueError(f"{entry.key}: RoPE bases must be finite and positive")
    if entry.layout == "volume_4d":
        axes = ("T", "X", "Y", "Z")
        if len(bases) == 1:
            bases = bases * 4
        elif len(bases) == 2:
            bases = (bases[0], bases[1], bases[1], bases[1])
    elif entry.layout == "grid_2d" and entry.key == "behavior/continuous":
        if entry.canvas[0] != 1 or entry.patch[0] != 1:
            raise ValueError("Behavior time-only RoPE requires a single constant row")
        axes = ("T",)
    elif entry.layout == "grid_2d":
        axes = ("row", "T")
        if len(bases) == 1:
            bases = bases * 2
    else:
        raise ValueError(f"{entry.key}: unsupported RoPE layout {entry.layout}")
    if len(bases) != len(axes):
        raise ValueError(f"{entry.key}: RoPE base count {len(bases)} does not match axes {axes}")
    return axes, bases


def inference_precision_spec(contract):
    """Per-contract inference-precision declaration.

    The v7 document is retained byte-for-byte for the reviewed migration. The live v8
    document additionally names the public-encode convolution policy, because v8 pins
    the stem's cuDNN convolution to FP32/no-TF32 while decode stays caller-owned.
    """
    if contract in LOADABLE_ASSET_CONTRACTS:
        return dict(scope=['encode', 'decode'], float32_matmul='ieee',
            tf32_matmul=False, autocast='caller_owned',
            convolution='caller_owned_decode_encode_stem_pinned',
            encode_convolution='fixed_fp32_cudnn_tf32_disabled',
            decode_convolution='caller_owned',
            restore_caller_matmul_policy=True, training_forward='caller_owned',
            global_policy_concurrency='serialize_interface_calls_no_external_policy_changes')
    if contract in (ASSET_CONTRACT_V7, ASSET_CONTRACT_V6):
        return dict(scope=['encode', 'decode'], float32_matmul='ieee',
            tf32_matmul=False, autocast='caller_owned', convolution='caller_owned',
            restore_caller_matmul_policy=True, training_forward='caller_owned',
            global_policy_concurrency='serialize_interface_calls_no_external_policy_changes')
    raise ValueError(f"unsupported Tokenizer asset contract {contract!r}")


def architecture_block(species, architecture=None):
    """The v11 ``architecture`` block: everything ``load_tokenizer`` needs to rebuild the
    Transformer blocks, nothing taken from the environment."""
    from .slot_policy import ARCHITECTURE_V3, architecture_spec
    resolved = architecture_spec(species, architecture)
    if resolved['contract'] != ARCHITECTURE_V3:
        raise ValueError(f"{ASSET_CONTRACT} requires tokenizer_architecture_v3, "
                         f"not {resolved['contract']!r}")
    return dict(resolved, depth=TRANSFORMER_DEPTH,
        qk_norm_layer='layernorm_per_head_eps_1e-6_on_q_and_k_before_rope',
        layerscale='per_channel_gain_on_attention_and_mlp_residual_branches',
        depth_scaled_init_rule='attn.proj.weight_and_mlp.fc2.weight_times_1/sqrt(2*depth)_at_construction',
        applies_to=['shared_encoder_blocks', 'shared_decoder_blocks_deep_copy_of_encoder',
                    'discriminator_encoder_copy'])


def architecture_from_block(block):
    """The recipe architecture document recorded in a v11 ``architecture`` block."""
    if not isinstance(block, dict) or any(k not in block for k in _ARCHITECTURE_KEYS):
        raise ValueError(f"{ASSET_CONTRACT} encoding has no complete architecture block")
    return {k: block[k] for k in _ARCHITECTURE_KEYS}


def normalization_block(entries):
    """The v11 ``normalization`` block, generated from the registry ``window_norm`` field.

    Per entry and slot it states whether the row mean is subtracted (``center``) and
    which row statistic is the divisor (``std`` about the mean, ``rms`` about zero).
    ``behavior/continuous`` decides per variable from its vocabulary; the fMRI entries
    keep the run-level volume statistics and produce no window statistics.
    """
    documents = {}
    for key, e in sorted(entries.items()):
        spec = e.window_norm
        if spec is None:
            raise ValueError(f"{key}: registry entry has no window_norm policy")
        if spec.policy == 'none':
            documents[key] = dict(policy='none', fmri=FMRI_NORMALIZATION)
            continue
        if spec.policy != WINDOW_NORM_POLICY:
            raise ValueError(f"{key}: unsupported window normalization {spec.policy!r}")
        slots = []
        for i in range(e.in_channels):
            name = e.slot_spec(i).name
            if spec.per_variable_override:
                slots.append(dict(name=name, center='by_vocabulary', statistic='by_vocabulary'))
            else:
                slot = e.window_norm_of(i)
                slots.append(dict(name=name, center=slot.center, statistic=slot.statistic))
        documents[key] = dict(policy=spec.policy, basis=spec.basis, scale=spec.scale,
            floor_rel=spec.floor_rel, floor_abs=spec.floor_abs, single_sample=spec.single_sample,
            per_variable_override=spec.per_variable_override, slots=slots)
    return dict(policy=WINDOW_NORM_POLICY, basis='physical', scale='row',
        statistic=dict(std='row_std_about_the_row_mean', rms='row_rms_about_zero'),
        center='subtract_the_row_mean_only_where_center_is_true',
        valid_samples='observed_and_finite_samples_of_the_row_at_least_two',
        floor=dict(rule='max(floor_rel*median(active_row_statistic_within_sensor_group_and_slot),'
                        'compute_std_floor(unit))',
                   floor_abs='brainmu_core.statistics.compute_std_floor',
                   unregistered_units='au',
                   population='all_rows_of_the_observation'),
        single_sample=dict(policy='group_rms', applies_to='static_response_n_time_1',
                           center=False, scale='rms_about_zero_of_all_valid_rows_then_floor'),
        inverse='physical=target*physical_scale+physical_offset;physical_offset_is_window_mean_'
                'on_center_rows_and_zero_elsewhere',
        entries=documents, fmri=FMRI_NORMALIZATION,
        sample_fields=list(WINDOW_SAMPLE_FIELDS))


def encoding_spec(species, *, contract=ASSET_CONTRACT, entries=None, geometry=None,
                  architecture=None):
    """Declared encoding document of ``contract``.

    ``architecture`` is meaningful only for the live v11 contract, which always carries
    ``tokenizer_architecture_v3``; ``None`` selects the registered v3 document. The
    v6/v7/v8/v9/v10 documents are unchanged byte for byte and describe v1 blocks only.
    """
    if contract not in (ASSET_CONTRACT, ASSET_CONTRACT_V8, ASSET_CONTRACT_V7, ASSET_CONTRACT_V6,
                        SLOT_ASSET_CONTRACT, FMRI_STATS_ASSET_CONTRACT):
        raise ValueError(f"unsupported Tokenizer asset contract {contract!r}")
    if contract == SLOT_ASSET_CONTRACT and species != 'mouse':
        raise ValueError('separate slot asset contract is only registered for Mouse')
    if contract != ASSET_CONTRACT and architecture is not None:
        raise ValueError(f"{contract!r} has no architecture block; it describes v1 blocks only")
    from .geometry import resolve_geometry, apply_geometry
    geometry = resolve_geometry(species, geometry)
    if geometry is not None and contract not in LOADABLE_ASSET_CONTRACTS:
        raise ValueError('model geometry requires a live asset contract')
    if entries is None:
        entries = {e.key: e for e in registry() if e.species == species}
        entries = apply_geometry(entries, geometry)
        if contract == FMRI_STATS_ASSET_CONTRACT:
            entries.pop(species + '/fmri_static', None)
    if contract == FMRI_STATS_ASSET_CONTRACT:
        expected = {e.key for e in registry().of_species(species) if e.representation != 'static'}
        if species not in {'human', 'monkey'} or set(entries) != expected:
            raise ValueError('Pooled statistics fallback requires every species entry except learned fMRI static')
    if not entries or any(e.species != species for e in entries.values()):
        raise ValueError(f"unknown or incompatible Tokenizer species {species!r}")
    if geometry is not None and entries != apply_geometry(entries, geometry):
        raise ValueError('model entries disagree with the declared geometry')
    if contract != ASSET_CONTRACT:
        entries = {key: _pre_v11_entry(e) for key, e in entries.items()}
    resolved = {}
    for key, e in entries.items():
        axes, bases = rope_axes(e)
        resolved[key] = dict(layout=e.layout, canvas=list(e.canvas), patch=list(e.patch),
                             in_channels=e.in_channels, position_capacity=list(e.position_capacity),
                             rope_axes=list(axes), rope_bases=list(bases),
                             normalize=e.normalize, activation=e.activation, loss=e.loss,
                             slots=[dict(name=s.name, normalize=s.normalize, activation=s.activation,
                                         loss=s.loss, loss_weight=s.loss_weight) for s in e.slots])
    payload = dict(contract=contract, species=species, entries=resolved,
        input=("caller_supplied_window_normalized_canvas_and_observation_mask"
               if contract == ASSET_CONTRACT else
               "caller_supplied_registry_normalized_canvas_and_observation_mask"),
        output_order="global_row_major", padding="zero_canvas_masked", position="asset_local",
        projection="valid_per_window_fp32", representation="eight_codebook_ids",
        inference_precision=inference_precision_spec(contract),
        prequant=dict(dimension=64, dtype='float32', stage='quant_proj_before_quantizer',
                      order='same_valid_tokens_as_ids', ids_are_continuous_features=False),
        static_response=dict(policy='brainmu_static_response_v1', n_time=1, time_coordinate=0,
            padding='independent_zero_canvas_other_columns_mask_false',
            mapping='response_uid_statistics_channel_ids_row_chunks'),
        token_layout="varlen_v3", post_quant_projection="valid_varlen_fp32",
        decoder_padding="zero_canvas_once_v3", attention="segment_local_varlen_v3",
        rope="layout_axes_TXYZ_or_rowT_or_behaviorT_v2",
        decode_output=("activated_window_normalized_values" if contract == ASSET_CONTRACT
                       else "activated_registry_normalized_values"),
        fmri_token_mask="brain_cell_any_v1", time_padding="zero_tail_masked_v1",
        fmri_brain_voxel_mask=dict(source="frozen_record_statistics_brain_mask",
            fallback="abs_temporal_mean_gt_1e-3_times_spatial_peak",
            loss_mask="brain_voxels_and_observed_frames", token_mask="any_observed_voxel_in_cell"),
        fmri_background_fill=dict(dynamic="zero", static="per_slot_foreground_minimum_within_placement",
            canvas_padding="zero_mask_false", time_padding="zero_mask_false"),
        fmri_loss=dict(observations="brain_voxels_only", missing_and_padding="excluded",
            static_background="excluded", type_drop="input_only_target_mask_unchanged",
            reconstruction="mean_observed_voxels_per_valid_cell_then_mean_valid_cells_per_slot",
            pearson=dict(axis="observed_spatial_voxels_per_frame", weight=0.02),
            dynamic_pooled=dict(target_mm=8, weight=0.1,
                kernel="max_1_round_8_div_voxel_size_mm", normalization="observed_voxels_only")))
    if contract in LOADABLE_ASSET_CONTRACTS:
        payload["encode_precision"] = encode_precision_policy()
    elif contract == ASSET_CONTRACT_V7:
        payload["encode_precision"] = encode_precision_policy(
            contract=PUBLIC_ENCODE_PRECISION_CONTRACT_V1)
    if contract == SLOT_ASSET_CONTRACT:
        payload['slot_encoding'] = {'mouse/calcium': slot_encoding_spec(entries['mouse/calcium'])}
        payload['output_order'] = 'sample_then_row_chunk_then_slot_then_row_major_for_separate_entries'
        payload['static_response']['mapping'] = 'response_uid_statistics_channel_ids_slot_streams'
    if contract == FMRI_STATS_ASSET_CONTRACT:
        payload['fmri_static_context'] = static_context_spec()
    if contract == ASSET_CONTRACT:
        payload['architecture'] = architecture_block(species, architecture)
        payload['normalization'] = normalization_block(entries)
    if geometry is not None:
        payload['geometry'] = geometry
    return payload


def validate_encoding_spec(spec, *, species=None, entries=None, contract=None):
    if not isinstance(spec, dict):
        raise ValueError("Tokenizer encoding specification must be an object")
    if contract is None:
        contract = spec.get("contract", ASSET_CONTRACT)
    expected = encoding_spec(species or spec.get("species"), contract=contract, entries=entries,
                             geometry=spec.get('geometry'))
    if spec != expected:
        missing = sorted(set(expected) - set(spec))
        changed = sorted(k for k in set(expected) & set(spec) if spec[k] != expected[k])
        raise ValueError(f"Tokenizer encoding contract changed; missing={missing}, incompatible={changed}")
