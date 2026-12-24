"""Explicit model geometry for the existing E4/E6/E7 patch choices.

The registry remains the delivered observation geometry. These choices affect
the model and training packing only; frozen evaluation observations are reused.
"""
from dataclasses import replace

from brainmu_tokenizer_v2._vendor.data.registry import registry

CONTRACT = 'tokenizer_model_geometry_v1'
FIELDS = ('canvas', 'patch', 'encoder_stem_stride', 'encoder_stage_strides',
          'position_capacity', 'max_tokens')


def _variant(entry, patch):
    if entry.key in {'human/eeg', 'human/ieeg', 'human/meg', 'monkey/eeg', 'monkey/ieeg'} and patch == (8, 8):
        changed = replace(entry, patch=patch, encoder_stage_strides=((2, 2), (2, 2)),
            max_tokens=entry.max_tokens * 2,
            position_capacity=(entry.position_capacity[0], entry.position_capacity[1] * 2))
    elif entry.key == 'mouse/spike' and patch == (8, 4):
        changed = replace(entry, patch=patch, encoder_stage_strides=((2, 2), (2, 1)),
            max_tokens=3840, position_capacity=(256, 60))
    elif entry.key == 'mouse/calcium' and patch == (8, 4):
        changed = replace(entry, patch=patch, encoder_stage_strides=((2, 2), (2, 1)),
            max_tokens=1920, position_capacity=(256, 30))
    elif entry.key == 'mouse/calcium' and patch == (8, 1):
        changed = replace(entry, patch=patch, encoder_stem_stride=(2, 1),
            encoder_stage_strides=((2, 1), (2, 1)), max_tokens=3840,
            position_capacity=(256, 120))
    else:
        raise ValueError(f'{entry.key}: unregistered model patch {patch}')
    changed.validate()
    return changed


def _document(entry):
    def lists(value):
        return [lists(x) for x in value] if isinstance(value, tuple) else value
    return {field: lists(getattr(entry, field)) for field in FIELDS}


def resolve_geometry(species, value=None):
    if value is None:
        return None
    if (not isinstance(value, dict) or value.get('contract') != CONTRACT
            or set(value) - {'contract', 'patches', 'resolved'}):
        raise ValueError('unsupported model geometry configuration')
    patches = value.get('patches')
    if not isinstance(patches, dict) or not patches:
        raise ValueError('explicit model geometry needs nonempty patch choices')
    base = {e.key: e for e in registry().of_species(species)}
    resolved = {}
    for key, patch in sorted(patches.items()):
        if (key not in base or not isinstance(patch, list) or len(patch) != 2
                or any(type(x) is not int or x <= 0 for x in patch)):
            raise ValueError('invalid model patch entry or dimensions')
        resolved[key] = _document(_variant(base[key], tuple(patch)))
    voltage = {species + '/eeg', species + '/ieeg'}
    if set(patches) & voltage and voltage <= set(base):
        if not voltage <= set(patches) or patches[species + '/eeg'] != patches[species + '/ieeg']:
            raise ValueError('shared voltage stem requires the same EEG and iEEG geometry')
    result = dict(contract=CONTRACT, patches={k: list(patches[k]) for k in sorted(patches)},
                  resolved=resolved)
    if 'resolved' in value and value != result:
        raise ValueError('model geometry disagrees with its registered CNN and token budget')
    return result


def apply_geometry(entries, geometry):
    result = dict(entries)
    if geometry is None:
        return result
    species = next(iter(entries.values())).species
    geometry = resolve_geometry(species, geometry)
    for key, patch in geometry['patches'].items():
        if key not in entries:
            raise ValueError('model geometry selects an absent entry')
        result[key] = _variant(registry()[key], tuple(patch))
    return result


def regrid_sample(sample, entry):
    """Count this model's cells without changing any frozen observation."""
    from .varlen import cell_any_mask
    expected = (entry.in_channels, *entry.canvas)
    if tuple(sample['mask'].shape) != expected or tuple(sample['input'].shape) != expected:
        raise ValueError('model patch choice requires the original observation canvas')
    mask, _ = cell_any_mask(sample['mask'].any(0, keepdim=True), entry.patch)
    return dict(sample, n_tokens=int(mask.sum()))
