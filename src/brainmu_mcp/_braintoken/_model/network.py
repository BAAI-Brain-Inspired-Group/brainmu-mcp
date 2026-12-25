"""BrainToken inference network. Only observed patches enter the Transformer."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..registry import Entry, registry
from .attention import WIDTH, Block, Layout, rotary_tables
from .convolution import Decoder, Encoder
from .quantization import LATENT_DIM, Projection, Quantizer
from .volumes import DetailRefiner


def patch_mask(entry: Entry, observed: Tensor) -> Tensor:
    """Mark a patch as valid if it contains at least one observed value."""
    shape = [n for pair in zip(entry.token_grid, entry.patch, strict=True) for n in pair]
    cells = observed.any(dim=0).reshape(shape)
    for axis in reversed(range(1, len(shape), 2)):
        cells = cells.any(dim=axis)
    return cells.flatten()


def coordinates(entry: Entry, mask: Tensor) -> Tensor:
    return mask.view(entry.token_grid).nonzero()


class BrainTokenModel(nn.Module):
    """One tokenizer with modality-specific projections and a shared latent space."""

    def __init__(self, name: str):
        super().__init__()
        self.entries = {key: e for key, e in registry().items() if e.species == name}
        self.shared_encoder_blocks = nn.ModuleList(Block() for _ in range(24))
        self.shared_encoder_norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.shared_decoder_blocks = nn.ModuleList(Block() for _ in range(24))
        self.shared_decoder_norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.cls_tokens = nn.ParameterDict()
        self.refiners = nn.ModuleDict()
        for entry in self.entries.values():
            key = entry.stem_key
            if key in self.encoders:
                continue
            self.encoders[key] = Encoder(entry)
            self.decoders[key] = Decoder(entry)
            self.cls_tokens[key] = nn.Parameter(torch.zeros(1, WIDTH))
            if entry.detail_refiner:
                self.refiners[key] = DetailRefiner(entry.in_channels)

        # fMRI branches share the middle stages but have different input and output layers.
        if "fmri_static" in self.encoders:
            dynamic = self.encoders["fmri_dynamic"].backbone
            self.encoders["fmri_static"].backbone.stages = dynamic.stages
            self.decoders["fmri_static"].up_conv2 = self.decoders["fmri_dynamic"].up_conv2
            self.decoders["fmri_static"].up_conv3 = self.decoders["fmri_dynamic"].up_conv3

        self.quant_proj = Projection(WIDTH, LATENT_DIM)
        self.post_quant_proj = Projection(LATENT_DIM, WIDTH)
        self.quantizer = Quantizer()

    def encode(self, entry: Entry, signal: Tensor, mask: Tensor) -> tuple[Tensor, ...]:
        cells = patch_mask(entry, mask)
        coords = coordinates(entry, cells)
        if not coords.shape[0]:
            raise ValueError(f"{entry.key} has no observed samples")
        if not torch.isfinite(signal).all():
            raise ValueError("Prepared inputs must be finite. Use the observation mask for gaps.")

        # Pin the attention implementation for the nearest-code decision.
        with sdpa_kernel([SDPBackend.MATH]):
            key = entry.stem_key
            tokens = self.encoders[key](signal.unsqueeze(0))[0, cells]
            x = torch.cat((self.cls_tokens[key], tokens))
            layout = Layout.from_lengths([len(x)], x.device)
            cos, sin = rotary_tables(entry, coords)
            # The class token has zero phase on every axis.
            cos = torch.cat([torch.ones_like(cos[:1]), cos])
            sin = torch.cat([torch.zeros_like(sin[:1]), sin])
            for block in self.shared_encoder_blocks:
                x = block(x, layout, cos, sin)
            features = self.shared_encoder_norm(x)[1:]
            layout = Layout.from_lengths([len(tokens)], x.device)
            z = self.quant_proj(features, layout)
            ids = self.quantizer.encode(z)
        return ids, cells, coords, z

    def features(
        self,
        entry: Entry,
        ids: Tensor,
        cells: Tensor,
        lengths: list[int],
        *,
        post_only: bool = False,
    ) -> Tensor:
        layout = Layout.from_lengths(lengths, ids.device)
        values = self.quantizer.decode(ids)
        x = self.post_quant_proj(values, layout)
        if post_only:
            return x
        coords = torch.cat([coordinates(entry, mask) for mask in cells])
        cos, sin = rotary_tables(entry, coords)
        for block in self.shared_decoder_blocks:
            x = block(x, layout, cos, sin)
        return self.shared_decoder_norm(x)

    def reconstruct(
        self, entry: Entry, features: Tensor, cells: Tensor, mask: Tensor, *, tiled: bool = False
    ) -> Tensor:
        key = entry.stem_key
        dense = features.new_zeros(entry.max_tokens, WIDTH)
        dense[cells] = features
        grid = dense.view(1, *entry.token_grid, WIDTH).movedim(-1, 1).contiguous()
        x = self.decoders[key](grid, tiled=tiled)
        if key in self.refiners:
            x = self.refiners[key](x)
        slots = [
            row.clamp(max=6).exp() if entry.slot_spec(i).activation == "exp" else row
            for i, row in enumerate(x[0])
        ]
        return torch.stack(slots) * mask
