"""Independent inference loading without trainer/optimizer dependencies."""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_model
from .asset import Tokenizer
from brainmu_tokenizer_v2._vendor._shim import file_sha
from .encoding_contract import (ASSET_CONTRACT, ASSET_CONTRACT_V8, LOADABLE_ASSET_CONTRACTS,
                                architecture_from_block, validate_encoding_spec)
from .slot_policy import SLOT_ASSET_CONTRACT, architecture_block_kwargs, architecture_spec
from .fmri_policy import FMRI_STATS_ASSET_CONTRACT


def load_tokenizer(directory, *, device="cpu"):
    root = Path(directory)
    complete = json.loads((root / "COMPLETE.json").read_text())
    stored_contract = complete.get("contract")
    if (stored_contract not in LOADABLE_ASSET_CONTRACTS or
            complete.get("encoding_spec_sha256") != file_sha(root / "encoding_spec.json")):
        raise ValueError(f"Tokenizer asset encoding identity mismatch: stored contract "
                         f"{stored_contract!r} is not one of the loadable {LOADABLE_ASSET_CONTRACTS!r}; "
                         f"a v5/v6/v7 asset is refused here and requires a reviewed precision reexport")
    if complete.get("sha256") != file_sha(root / "ema.safetensors"):
        raise ValueError("Tokenizer asset content identity mismatch")
    spec = json.loads((root / "encoding_spec.json").read_text())
    # Fail before any model allocation. A missing, changed or downgraded public
    # encode precision policy is an encoding-contract change, and legacy v5/v6/v7
    # assets are not silently upgraded: they must go through the reviewed
    # ``precision_reexport`` migration first.
    validate_encoding_spec(spec.get("encoding"), species=spec.get("species"),
                           contract=stored_contract)
    with safe_open(root / "ema.safetensors", framework="pt", device="cpu") as handle:
        if (handle.metadata() or {}).get("contract") != stored_contract:
            raise ValueError("Tokenizer weights metadata contract mismatch")
    geometry = spec['encoding'].get('geometry')
    if stored_contract == FMRI_STATS_ASSET_CONTRACT:
        from .fmri import DynamicStatsTokenizer
        model = DynamicStatsTokenizer(spec['species'], grad_checkpointing=False, geometry=geometry)
    elif stored_contract == SLOT_ASSET_CONTRACT:
        from .calcium import SeparateSlotsTokenizer
        model = SeparateSlotsTokenizer(spec['species'], grad_checkpointing=False, geometry=geometry)
    elif stored_contract == ASSET_CONTRACT:
        # v11: the structure comes from the validated ``architecture`` block alone,
        # never from a recipe, the environment or a module default.
        architecture = architecture_spec(spec['species'],
                                         architecture_from_block(spec['encoding'].get('architecture')))
        model = Tokenizer(spec["species"], grad_checkpointing=False, geometry=geometry,
                          architecture=architecture, **architecture_block_kwargs(architecture))
    elif stored_contract == ASSET_CONTRACT_V8:
        # v8: the original v1 blocks, all three stabilisers explicitly off.
        architecture = architecture_spec(spec['species'],
                                         dict(contract='tokenizer_architecture_v1', entry_modes={}))
        model = Tokenizer(spec["species"], grad_checkpointing=False, geometry=geometry,
                          architecture=architecture, **architecture_block_kwargs(architecture))
    else:
        raise ValueError(f'unsupported Tokenizer asset contract {stored_contract!r}')
    model = model.to(device).eval()
    # The rebuilt model's own document (contract included) must equal the stored one.
    if spec["encoding"] != model.encoding_spec():
        raise ValueError("Tokenizer encoding contract changed")
    # nn.Module.to accepts torch.device; safetensors expects its string form.
    storage_device = str(device) if isinstance(device, torch.device) else device
    load_model(model, str(root / "ema.safetensors"), strict=True, device=storage_device)
    return model
