"""Architecture specifications and slot routing."""
from dataclasses import asdict, replace
import json

SLOT_ASSET_CONTRACT = 'tokenizer_asset_v9'
SEPARATE = 'separate_stems_signal_select'


ARCHITECTURE_V1 = 'tokenizer_architecture_v1'
ARCHITECTURE_V2 = 'tokenizer_architecture_v2'
ARCHITECTURE_V3 = 'tokenizer_architecture_v3'
# The three v3 block stabilisers, all off: the exact v1/v2 block construction.
BLOCK_KWARGS_OFF = dict(qk_norm=False, layerscale_init=None, depth_scaled_init=False)
# tokenizer_architecture_v3: q/k LayerNorm, LayerScale with
# initial gain 1e-4 on both residual branches, and attn.proj / mlp.fc2 weights scaled by
# 1/sqrt(2*depth) at construction. A partial
# combination is a different architecture and needs its own contract id.
BLOCK_KWARGS_V3 = dict(qk_norm=True, layerscale_init=1e-4, depth_scaled_init=True)


def architecture_spec(species, value=None):
    """Registered architecture of a frozen training recipe.

    The default is ``tokenizer_architecture_v3`` without entry modes: the original
    joint design (two-slot Mouse calcium, learned static fMRI branch) with the three
    block stabilisers. Legacy layouts require an explicit architecture declaration.
    """
    if species not in {'human', 'monkey', 'mouse', 'behavior'}:
        raise ValueError('unknown tokenizer species')
    expected = dict(contract=ARCHITECTURE_V3, entry_modes={}, **BLOCK_KWARGS_V3)
    original = dict(contract=ARCHITECTURE_V1, entry_modes={})
    from .fmri_policy import POOLED_STATIC
    fallback = dict(contract=ARCHITECTURE_V2,
                    entry_modes={species + '/fmri_static': POOLED_STATIC})
    separate = dict(contract=ARCHITECTURE_V1, entry_modes={'mouse/calcium': SEPARATE})
    if value == original:
        return original
    if species in {'human', 'monkey'} and value == fallback:
        return fallback
    if species == 'mouse' and value == separate:
        return separate
    if value is not None and not _same_document(value, expected):
        raise ValueError('recipe does not select the registered tokenizer architecture')
    return expected


def _same_document(value, expected):
    # ``1e-4 == 0.0001`` but ``True == 1``: require the exact value types as well, so a
    # recipe cannot declare ``qk_norm: 1`` or an integer LayerScale gain.
    return (isinstance(value, dict) and value == expected
            and all(type(value[k]) is type(v) for k, v in expected.items()))


def architecture_block_kwargs(resolved):
    """Transformer block construction options of a resolved architecture document."""
    if resolved.get('contract') == ARCHITECTURE_V3:
        if (resolved.get('entry_modes') != {}
                or {k: resolved.get(k) for k in BLOCK_KWARGS_V3} != BLOCK_KWARGS_V3):
            raise ValueError('tokenizer_architecture_v3 requires exactly the registered block stabilisers')
        return dict(BLOCK_KWARGS_V3)
    if resolved.get('contract') in (ARCHITECTURE_V1, ARCHITECTURE_V2):
        if set(resolved) != {'contract', 'entry_modes'}:
            raise ValueError('v1/v2 architectures carry no block options')
        return dict(BLOCK_KWARGS_OFF)
    raise ValueError(f"unknown tokenizer architecture {resolved.get('contract')!r}")


def separate_entries(entry):
    if entry.key != 'mouse/calcium' or entry.in_channels != 2 or len(entry.slots) != 2:
        raise ValueError('separate signal_select requires the two-slot Mouse calcium entry')
    result = {}
    for slot, name in enumerate(('calcium', 'event')):
        spec = entry.slots[slot]
        branch = replace(entry, in_channels=1, slots=(), stem_group=name,
            accepts_groups={g: entry.accepts_groups[g] for g in spec.sensor_groups},
            loss=spec.loss, activation=spec.activation, resample=spec.resample, normalize=spec.normalize,
            allowed_augmentations=entry.allowed_augmentations - {'type_drop'})
        branch.validate()
        result[slot] = branch
    return result


def slot_encoding_spec(entry):
    branches = {}
    for slot, branch in separate_entries(entry).items():
        doc = asdict(branch)
        # The v9 document predates the registry window_norm field; dropping
        # it keeps the reviewed v9 document byte-identical. v11 carries the
        # normalization only in its own ``normalization`` block.
        doc.pop('window_norm', None)
        doc['allowed_augmentations'] = sorted(branch.allowed_augmentations)
        branches[str(slot)] = json.loads(json.dumps(doc, sort_keys=True, allow_nan=False))
    return dict(policy=SEPARATE, branches=branches,
        training='uniform_choice_among_observed_slots_per_window',
        training_loss='selected_slot_only_original_observation_mask_preserved',
        type_drop='disabled_single_selected_slot_is_not_a_cross_slot_completion_task',
        evaluation='all_observed_slots_independently',
        public_encode='all_observed_slots_independently',
        stream_order='input_sample_then_row_chunk_then_slot',
        token_order='row_major_within_stream',
        required_mapping=['slot_ids', 'slot_streams', 'sample_ids', 'cu_seqlens'],
        token_budget='sum_valid_tokens_of_encoded_slot_streams',
        decode='scatter_each_slot_stream_to_its_original_sample_and_rows')
