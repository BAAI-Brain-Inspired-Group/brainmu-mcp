"""One registry-driven VQGAN generator for Human, Monkey, Mouse and Behavior."""
from __future__ import annotations

import copy
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.vision_transformer import Block

from brainmu_tokenizer_v2._vendor.data.registry import registry
from .cnn import (VitCfg, VitConvCfg, MbConvStages, MbConvStages4D,
                  Upsample2d, Upsample4d, InvMbConvLNBlock, InvMbConvLNBlock4D,
                  InvStem, InvStem4D, PseudoConv4d, LayerNormAct4d)
from .projection import AttnProjection
from .quant import VectorQuantizerM
from .rope import RopeBlock
from .varlen import (cell_any_mask, tokens_from_mask, rope_from_coords,
                     identity_rope_rows)
from .encoding_contract import ASSET_CONTRACT, ASSET_CONTRACT_V8, encoding_spec, rope_axes
from .inference_precision import (cnn_fp32_context, encode_precision_policy, ieee_matmul,
                                  sdpa_policy_context)


def _stages(entry):
    # The two registry stages are followed by a stride-one width projection.
    # Never inherit ViTamin's historical implicit extra factor of two.
    strides = list(entry.encoder_stage_strides)
    while len(strides) < 3:
        strides.append((1,) * len(entry.canvas))
    if len(strides) != 3:
        raise ValueError(f"{entry.key}: expected two stages and an optional projection stride")
    total = tuple(math.prod(s[a] for s in [entry.encoder_stem_stride, *strides])
                  for a in range(len(entry.canvas)))
    if total != entry.patch:
        raise ValueError(f"{entry.key}: CNN stride {total} differs from patch {entry.patch}")
    return tuple(strides)


CNN_GROUPS = ("by_area", "same_crop")
CNN_EXECUTIONS = ("full_canvas", "per_window_valid_crop_v1")


def _device_long(values, device):
    """A small host list as a device long tensor without blocking the host: staged in pinned memory and copied
    asynchronously (the caching host allocator keeps the staging block until the copy has run). Execution only."""
    t = torch.tensor(values, dtype=torch.long)
    if device.type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def _join_encoded(parts, chunks=None):
    """One-window ``_encode_entry`` results joined as the batch result, in window order."""
    import itertools
    keys = set(parts[0])
    if any(set(p) != keys for p in parts) or keys - {"ids", "token_mask", "grid", "prequant", "coordinates",
                                                     "sample_ids", "cu_seqlens", "responses", "encoder_features"}:
        raise ValueError("cannot join encodings with different or unknown fields")
    if any(tuple(p["grid"]) != tuple(parts[0]["grid"]) for p in parts):
        raise ValueError("cannot join encodings on different token grids")
    counts = [int(p["ids"].shape[0]) for p in parts]
    cu = parts[0]["cu_seqlens"]
    out = dict(ids=torch.cat([p["ids"] for p in parts]), token_mask=torch.cat([p["token_mask"] for p in parts]),
               grid=parts[0]["grid"], prequant=torch.cat([p["prequant"] for p in parts]),
               coordinates=torch.cat([p["coordinates"] for p in parts]),
               sample_ids=torch.cat([p["sample_ids"] + i for i, p in enumerate(parts)]),
               cu_seqlens=torch.tensor([0, *itertools.accumulate(counts)], dtype=cu.dtype, device=cu.device))
    if "encoder_features" in keys:
        out["encoder_features"] = torch.cat([p["encoder_features"] for p in parts])
    if "responses" in keys:
        out["responses"] = [r for p in parts for r in p["responses"]]
    if chunks is not None:
        out["row_chunks"] = chunks
    return out


def entry_cnn_chunk(cnn_chunk, key):
    """The ``model_runtime.cnn_chunk`` of entry ``key``: an int applies to every entry, a dict names entries (others 1)."""
    return int(cnn_chunk.get(key, 1)) if isinstance(cnn_chunk, dict) else int(cnn_chunk)


def max_cnn_chunk(cnn_chunk):
    """The largest windows-per-call limit of a ``model_runtime.cnn_chunk`` (int or per-entry dict)."""
    return max(cnn_chunk.values(), default=1) if isinstance(cnn_chunk, dict) else int(cnn_chunk)


def cnn_crop_margin(entry):
    """Tokens kept past the last valid token on each axis so that cropping the canvas there cannot
    change any valid output of EncoderCNN or DecoderCNN (their receptive field, from the code).

    Every spatial layer is a 3x3 kernel with padding 1 (shortcut convolutions and max / average
    pools included), so an encoder output index ``o`` reads input indices up to ``o*stride + 1``
    and a decoder output pixel ``q`` reads up to ``floor((q + 1) / up)`` of the layer below. The
    margin is the larger reach, in tokens, rounded up; an axis of extent 1 is never cropped.
    Conservative: both CNNs read zeros past the valid region on both paths in their first layer.
    Human / Monkey voltage, MEG, fNIRS: 5 x 5 (encoder 38 px, decoder 3 tokens); spike 5 x 7;
    calcium 5 x 12; Mouse EEG / Behavior 0 x 5."""
    stem, (s1, s2, s3) = entry.encoder_stem_stride, _stages(entry)
    margin = []
    for axis, patch in enumerate(entry.patch):
        # Encoder, output-to-input order: pool, stage 2 (3 + strided), stage 1 (1 + strided), stem.
        reach = 0
        for s in (s3[axis], 1, 1, 1, s2[axis], 1, s1[axis], 1, stem[axis]):
            reach = reach * s + 1
        encoder = reach - (patch - 1)  # pixels past the last pixel of the token
        # Decoder, output-to-input order: head (3 convs, up s3), up_conv3 (1 block + up block),
        # up_conv2 (3 blocks + up block), up_conv1 (conv, up); an up block = 2 convs, up.
        # ``p`` ends as the last token index read by the last pixel of token 0.
        p = patch - 1
        for convs, up in ((3, s3[axis]), (3, s2[axis]), (5, s1[axis]), (1, stem[axis])):
            p = (p + convs) // up
        margin.append(max(-(-encoder // patch), p) if entry.canvas[axis] > 1 else 0)
    return tuple(margin)


def crop_bucket(n, full):
    """Crop extent in tokens on either axis: the smallest of 1, 2, 3, 4, 6, 8, 12, 16, 24, ... (2^k and
    3 * 2^(k-1)) that is >= n, capped at the full grid ``full``. Geometric buckets keep the number of distinct
    CNN shapes logarithmic in the canvas size."""
    n = min(int(n), int(full))
    b = 1
    while b < n:
        b = b * 3 // 2 if b > 1 and (b & (b - 1)) == 0 else (b * 4 // 3 if b > 2 else b * 2)
    return min(b, int(full))


def _rope_args(entry, coords):
    axes, bases = rope_axes(entry)
    expected = len(entry.canvas)
    if coords.ndim != 2 or coords.shape[1] != expected:
        raise ValueError(f"{entry.key}: expected {expected} coordinate axes, got {tuple(coords.shape)}")
    if len(axes) == 1:
        # Only Behavior has a constant row and a single positional axis.
        return coords[:, -1:], bases
    return coords, bases


class EncoderCNN(nn.Module):
    def __init__(self, entry, grad_checkpointing=True):
        super().__init__()
        cfg = VitCfg(embed_dim=(160, 320, 1024), depths=(2, 4, 1), stem_width=160,
                     conv_cfg=VitConvCfg(norm_layer="layernorm2d", norm_eps=1e-6),
                     strides=_stages(entry), stem_stride=entry.encoder_stem_stride)
        cls = MbConvStages if entry.layout == "grid_2d" else MbConvStages4D
        kwargs = {"img_size" if entry.layout == "grid_2d" else "volume_size": entry.canvas}
        self.backbone = cls(cfg=cfg, in_chans=entry.in_channels,
                            grad_checkpointing=grad_checkpointing,
                            shortcut_downsample=entry.shortcut_downsample, **kwargs)

    def forward(self, x):
        return self.backbone(x).flatten(2).transpose(1, 2)


class RefinedHead4D(InvStem4D):
    """Three convolutional layers, matching the registry's refined head."""
    def __init__(self, in_chs, out_chs, scale_factor):
        super().__init__(in_chs, in_chs, scale_factor=scale_factor)
        self.norm2 = LayerNormAct4d(in_chs, act_layer="gelu", norm_eps=1e-6)
        self.conv3 = PseudoConv4d(in_chs, out_chs, kernel_size=3, bias=True)

    def forward(self, x):
        return self.conv3(self.norm2(super().forward(x)))


class DecoderCNN(nn.Module):
    def __init__(self, entry, grad_checkpointing=True):
        super().__init__()
        self.volume = entry.layout == "volume_4d"
        self.grad_checkpointing = grad_checkpointing
        strides = _stages(entry)
        up = Upsample4d if self.volume else Upsample2d
        block = InvMbConvLNBlock4D if self.volume else InvMbConvLNBlock
        self.up_conv1 = up(1024, 320, scale_factor=entry.encoder_stem_stride)
        unit = (1,) * len(entry.canvas)
        self.up_conv2 = nn.Sequential(*[
            block(320, 320, stride=strides[0] if i == 0 else unit,
                  grad_checkpointing=grad_checkpointing) for i in range(4)])
        self.up_conv3 = nn.Sequential(*[
            block(320 if i == 0 else 160, 160, stride=strides[1] if i == 0 else unit,
                  grad_checkpointing=grad_checkpointing) for i in range(2)])
        head = RefinedHead4D if self.volume else InvStem
        self.up_conv4 = head(in_chs=160, out_chs=entry.in_channels, scale_factor=strides[2])

    def forward(self, x):
        for layer in (self.up_conv1, self.up_conv2, self.up_conv3, self.up_conv4):
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


class DetailRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(channels, 16, 3, padding=1), nn.GELU(),
                                 nn.Conv3d(16, 16, 3, padding=1, groups=16), nn.GELU(),
                                 nn.Conv3d(16, channels, 1))

    def forward(self, x):
        b, c, t, sx, sy, sz = x.shape
        frames = x.permute(0, 2, 1, 3, 4, 5).reshape(b*t, c, sx, sy, sz)
        y = frames + 0.2 * self.net(frames)
        return y.reshape(b, t, c, sx, sy, sz).permute(0, 2, 1, 3, 4, 5)


class Tokenizer(nn.Module):
    # ``contract`` is the token-layout tag recorded in training identity. The asset
    # encoding/precision contract is a separate identity; aliasing the two made
    # ``encoding_spec()`` raise for every live instance.
    contract = "varlen_v3"
    # The class declares the live contract (v11, ``tokenizer_architecture_v3``). An
    # instance built with the original v1 blocks overrides it with ``tokenizer_asset_v8``
    # (instance attribute only; the v9/v10 fallback subclasses declare their own).
    asset_contract = ASSET_CONTRACT

    def __init__(self, species: str, *, grad_checkpointing=True, depth=24, drop_path=0.1,
                 _exclude_fmri_static=False, geometry=None, cnn_chunk=1, cnn_outer_checkpoint=True,
                 transformer_checkpoint=None, qk_norm=False, layerscale_init=None,
                 depth_scaled_init=False, architecture=None, cnn_execution="full_canvas", cnn_group="by_area",
                 compile_blocks=False, transformer_checkpoint_every=1, cnn_channels_last=False,
                 cnn_index_fastpath=False, attn_flash_autocast=False):
        super().__init__()
        self.species = species
        # Structure is selected only by a declared architecture document; the block
        # options must be exactly the ones that document registers.
        from .slot_policy import (ARCHITECTURE_V3, BLOCK_KWARGS_OFF, architecture_block_kwargs,
                                  architecture_spec)
        blocks = dict(qk_norm=qk_norm, layerscale_init=layerscale_init,
                      depth_scaled_init=depth_scaled_init)
        if architecture is not None:
            architecture = architecture_spec(species, architecture)
            if blocks != architecture_block_kwargs(architecture):
                raise ValueError('Transformer block options disagree with the declared architecture')
        elif blocks != BLOCK_KWARGS_OFF:
            raise ValueError('block stabilisers require an explicitly declared tokenizer_architecture_v3')
        self.architecture = architecture
        v3 = architecture is not None and architecture['contract'] == ARCHITECTURE_V3
        if v3 and type(self).asset_contract != ASSET_CONTRACT:
            raise ValueError('tokenizer_architecture_v3 is only registered for the joint Tokenizer')
        if not v3 and type(self).asset_contract == ASSET_CONTRACT:
            self.asset_contract = ASSET_CONTRACT_V8
        # Execution only (same math): how many windows one CNN call processes, and
        # whether the whole CNN call is checkpointed on top of its per-stage checkpoints.
        # A global integer or per-entry limits. Missing entries default to one.
        if type(cnn_chunk) is dict:
            if not all(type(k) is str and type(v) is int and v >= 1 for k, v in cnn_chunk.items()):
                raise ValueError('cnn_chunk must be a positive integer or {entry key: positive integer}')
            cnn_chunk = dict(cnn_chunk)
        elif type(cnn_chunk) is not int or cnn_chunk < 1:
            raise ValueError('cnn_chunk must be a positive integer')
        self.cnn_chunk = cnn_chunk
        if cnn_group not in CNN_GROUPS:
            raise ValueError(f"unknown cnn_group {cnn_group!r}; allowed {CNN_GROUPS}")
        self.cnn_group = cnn_group
        # Execution only: torch.compile each shared Transformer block's varlen forward, fusing its
        # per-token element-wise work (norms, RoPE, residuals, layer scale); attention stays the same kernel.
        self.compile_blocks = bool(compile_blocks)
        # Execution only: with transformer_checkpoint, recompute every k-th shared block only
        # (k = 1: every block, the previous behaviour); the others keep their activations (more memory, less compute).
        if type(transformer_checkpoint_every) is not int or transformer_checkpoint_every < 1:
            raise ValueError('transformer_checkpoint_every must be a positive integer')
        self.transformer_checkpoint_every = transformer_checkpoint_every
        # Execution only: grid_2d CNN calls run in channels_last (NHWC). timm's LayerNorm2d permutes to
        # channels-last for every norm, so an NCHW input paid a copy per norm and cuDNN a layout conversion per conv.
        self.cnn_channels_last = bool(cnn_channels_last)
        # Execution only: the per-call token gather (encode) and scatter (decode) of a contiguous window
        # range reuse the batch's token positions instead of a boolean mask per call (each a device sync: nonzero,
        # plus .item() checks); same positions in the same order, so the values are the same.
        self.cnn_index_fastpath = bool(cnn_index_fastpath)
        # Execution only: varlen attention of float32 q/k under CUDA autocast uses flash-attn after the
        # autocast cast (modeling/unitok/varlen.FLASH_UNDER_AUTOCAST) instead of the padded cuDNN SDPA fallback.
        if attn_flash_autocast:
            from . import varlen as _varlen
            _varlen.FLASH_UNDER_AUTOCAST = True
        self.cnn_outer_checkpoint = bool(cnn_outer_checkpoint)
        if cnn_execution not in CNN_EXECUTIONS:
            raise ValueError(f"unknown cnn_execution {cnn_execution!r}; allowed {CNN_EXECUTIONS}")
        self.cnn_execution = cnn_execution
        # Transformer blocks may drop checkpointing independently of the CNNs.
        self.transformer_checkpoint = grad_checkpointing if transformer_checkpoint is None else bool(transformer_checkpoint)
        self.entries = {e.key: e for e in registry().of_species(species)}
        from .geometry import resolve_geometry, apply_geometry
        self.geometry = resolve_geometry(species, geometry)
        self.entries = apply_geometry(self.entries, self.geometry)
        if _exclude_fmri_static:
            from .fmri_policy import FMRI_STATS_ASSET_CONTRACT
            if self.asset_contract != FMRI_STATS_ASSET_CONTRACT or species not in {'human', 'monkey'}:
                raise ValueError('static branch exclusion requires the explicit pooled-statistics asset contract')
            self.entries.pop(species + '/fmri_static')
        if not self.entries:
            raise ValueError(f"unknown tokenizer species {species}")
        if depth != 24:
            raise ValueError("tokenizer architecture requires all 24 ViT-L layers")
        self.grad_checkpointing = grad_checkpointing
        self.shared_encoder_blocks = nn.ModuleList([
            RopeBlock(Block(dim=1024, num_heads=16, mlp_ratio=4, qkv_bias=True,
                            qk_norm=qk_norm, init_values=layerscale_init,
                            norm_layer=partial(nn.LayerNorm, eps=1e-6),
                            act_layer=partial(nn.GELU, approximate="tanh"),
                            drop_path=drop_path*i/max(1, depth-1))) for i in range(depth)])
        if depth_scaled_init:
            # Residual output projections start at 1/sqrt(2*depth) of their default
            # initialisation. No RNG is consumed, so every other tensor is identical to
            # the v1 construction under the same seed. The decoder blocks below and the
            # discriminator encoder copy inherit the scaled weights by deep copy.
            with torch.no_grad():
                for blk in self.shared_encoder_blocks:
                    blk.attn.proj.weight.mul_(1.0 / math.sqrt(2 * depth))
                    blk.mlp.fc2.weight.mul_(1.0 / math.sqrt(2 * depth))
        self.shared_encoder_norm_pre = nn.Identity()
        self.shared_encoder_norm = nn.LayerNorm(1024, eps=1e-6)
        self.shared_decoder_blocks = copy.deepcopy(self.shared_encoder_blocks)
        self.shared_decoder_norm_pre = nn.Identity()
        self.shared_decoder_norm = nn.LayerNorm(1024, eps=1e-6)
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.cls_tokens = nn.ParameterDict()
        self.refiners = nn.ModuleDict()
        for entry in self.entries.values():
            key = self.stem_name(entry)
            if key in self.encoders:
                continue
            self.encoders[key] = EncoderCNN(entry, grad_checkpointing)
            self.decoders[key] = DecoderCNN(entry, grad_checkpointing)
            self.cls_tokens[key] = nn.Parameter(torch.zeros(1, 1024))
            nn.init.normal_(self.cls_tokens[key], std=0.02)
            if entry.detail_refiner:
                self.refiners[key] = DetailRefiner(entry.in_channels)
        # The dynamic/static paths share the spatial CNN stages, while
        # temporal stems, width projections and output slots remain distinct.
        dynamic = next((e for e in self.entries.values() if e.representation == "dynamic"), None)
        static = next((e for e in self.entries.values() if e.representation == "static"), None)
        if dynamic and static:
            d, s = self.stem_name(dynamic), self.stem_name(static)
            self.encoders[s].backbone.stages = self.encoders[d].backbone.stages
            self.decoders[s].up_conv2 = self.decoders[d].up_conv2
            self.decoders[s].up_conv3 = self.decoders[d].up_conv3
        self.quant_proj = AttnProjection(1024, 64, 16)
        self.post_quant_proj = AttnProjection(64, 1024, 16)
        self.quantizer = VectorQuantizerM(32768, 64, beta=0.25, num_codebooks=8)

    @staticmethod
    def stem_name(entry):
        return entry.stem_key.split("/", 1)[-1]

    def _recompute_block(self, i):
        return i % getattr(self, "transformer_checkpoint_every", 1) == 0

    def _block_forward(self, block):
        """``block.forward_varlen``, compiled once per block when ``compile_blocks`` (execution only)."""
        if not getattr(self, "compile_blocks", False):
            return block.forward_varlen
        cache = self.__dict__.setdefault("_compiled_blocks", {})
        fn = cache.get(id(block))
        if fn is None:
            fn = cache[id(block)] = torch.compile(block.forward_varlen, dynamic=True)
        return fn

    def _cnn_chunk(self, entry):
        """Windows per CNN call: at most `cnn_chunk`, and small enough that the widest
        full-resolution activation (<= 1024 channels) stays below 2**31 elements, the
        limit of several CUDA kernels (e.g. nearest upsampling)."""
        per_window = 1024 * entry.in_channels * math.prod(entry.canvas)
        return max(1, min(entry_cnn_chunk(self.cnn_chunk, entry.key), (2**31 - 1) // per_window))

    def _cnn_chunk_sizes(self, entry):
        """Window counts of the CNN calls: powers of two up to the chunk limit."""
        limit = 1 << (self._cnn_chunk(entry).bit_length() - 1)
        return [1 << i for i in range(limit.bit_length())]

    def _chunk_bounds(self, n, entry):
        """Window ranges [start, stop) of the CNN calls for n windows (13 -> 8 + 4 + 1).

        Each new input shape requires a cuDNN execution plan. Power-of-two
        calls keep the shapes to a few sizes. Windows pass the CNN independently
        (per-window LayerNorm), so the grouping does not change the result."""
        limit = self._cnn_chunk_sizes(entry)[-1]
        bounds, start = [], 0
        while start < n:
            size = min(limit, 1 << ((n - start).bit_length() - 1))
            bounds.append((start, start + size))
            start += size
        return bounds

    # Execution only, for tests and equivalence checks: crop in eval mode too (never set in training,
    # evaluation or export code).
    cnn_crop_in_eval = False

    def _crop_active(self, entry):
        return (getattr(self, "cnn_execution", "full_canvas") == "per_window_valid_crop_v1"
                and entry.layout == "grid_2d" and (self.training or getattr(self, "cnn_crop_in_eval", False)))

    def _cnn_calls(self, entry, token_mask, grid):
        """The CNN calls of one batch: (window indices, cropped token grid or None) per call.

        Full canvas: consecutive windows in the power-of-two chunks of ``_chunk_bounds``.
        ``per_window_valid_crop_v1``: each window's crop is its last valid token row / column plus
        ``cnn_crop_margin``, bucketed by ``crop_bucket``; windows are ordered by crop size (stable)
        before chunking, and a call runs on the largest crop of its windows (one window per call
        when ``cnn_chunk`` is 1, as for Human). Windows pass the CNN independently (per-window
        LayerNorm), so neither the grouping nor the crop changes a valid output."""
        n = token_mask.shape[0]
        if not self._crop_active(entry):
            return [(list(range(start, stop)), None) for start, stop in self._chunk_bounds(n, entry)]
        gh, gw = grid
        m = token_mask.view(n, gh, gw)
        last = torch.stack([(m.any(2) * torch.arange(1, gh + 1, device=m.device)).amax(1),
                            (m.any(1) * torch.arange(1, gw + 1, device=m.device)).amax(1)]).tolist()
        mr, mc = cnn_crop_margin(entry)
        sizes = [(crop_bucket(r + mr, gh), crop_bucket(c + mc, gw)) for r, c in zip(*last)]
        order = sorted(range(n), key=lambda i: (sizes[i][0] * sizes[i][1], sizes[i], i))
        groups = [order] if getattr(self, "cnn_group", "by_area") == "by_area" else \
            [[i for i in order if sizes[i] == size] for size in dict.fromkeys(sizes[i] for i in order)]
        calls = []
        for group in groups:
            for start, stop in self._chunk_bounds(len(group), entry):
                index = group[start:stop]
                crop = (max(sizes[i][0] for i in index), max(sizes[i][1] for i in index))
                calls.append((index, None if crop == (gh, gw) else crop))
        return calls

    def crop_shapes(self, entry_key):
        """Every token grid a ``per_window_valid_crop_v1`` CNN call of this entry can run on (full grid included)."""
        entry = self.entries[entry_key]
        _, (gh, gw) = cell_any_mask(torch.ones((1, *entry.canvas), dtype=torch.bool), entry.patch)
        mr, mc = cnn_crop_margin(entry)
        rows = sorted({crop_bucket(n + mr, gh) for n in range(1, gh + 1)})
        cols = sorted({crop_bucket(n + mc, gw) for n in range(1, gw + 1)})
        return [(r, c) for r in rows for c in cols]

    def warm_cnn_crop_plans(self, entry_keys, device):
        """``warm_cnn_plans`` for every (windows per call, crop shape) a ``per_window_valid_crop_v1`` step
        can use, so no step builds a cuDNN plan. Returns the number of shapes warmed."""
        shapes, done = 0, set()
        with torch.random.fork_rng(devices=[device]), torch.autocast("cuda", dtype=torch.bfloat16):
            for key in entry_keys:
                entry = self.entries[key]
                name = self.stem_name(entry)
                if entry.layout != "grid_2d" or name in done:
                    continue
                done.add(name)
                modules = [self.encoders[name], self.decoders[name]] + ([self.refiners[name]] if name in self.refiners else [])
                params = [p for mod in modules for p in mod.parameters() if p.requires_grad]
                for size in self._cnn_chunk_sizes(entry):
                    for r, c in self.crop_shapes(key):
                        x = torch.zeros((size, entry.in_channels, r * entry.patch[0], c * entry.patch[1]),
                                        device=device)
                        z = torch.zeros((size, 1024, r, c), device=device)
                        if getattr(self, "cnn_channels_last", False):   # warm the layout training runs in
                            x, z = (t.contiguous(memory_format=torch.channels_last) for t in (x, z))
                        x.requires_grad_(True); z.requires_grad_(True)
                        y = self.decoders[name](z)
                        if name in self.refiners:
                            y = self.refiners[name](y)
                        out = self.encoders[name](x).float().sum() + y.float().sum()
                        torch.autograd.grad(out, [x, z, *params], allow_unused=True)
                        shapes += 1
        torch.cuda.synchronize(device)
        return shapes

    def warm_cnn_plans(self, entry_keys, device):
        """Build the convolution plans of every CNN call shape before training.

        Execution only: gradients are returned rather than accumulated and the RNG
        state is restored, so parameters, optimizer state and random streams are
        unchanged. The inputs require grad so the discriminator's input-gradient
        plans are built as well."""
        with torch.random.fork_rng(devices=[device]), torch.autocast("cuda", dtype=torch.bfloat16):
            for key in entry_keys:
                entry = self.entries[key]
                name = self.stem_name(entry)
                _, grid = cell_any_mask(torch.ones((1, *entry.canvas), dtype=torch.bool, device=device), entry.patch)
                modules = [self.encoders[name], self.decoders[name]] + ([self.refiners[name]] if name in self.refiners else [])
                params = [p for m in modules for p in m.parameters() if p.requires_grad]
                for size in self._cnn_chunk_sizes(entry):
                    x = torch.zeros((size, entry.in_channels, *entry.canvas), device=device, requires_grad=True)
                    z = torch.zeros((size, 1024, *grid), device=device, requires_grad=True)
                    y = self.decoders[name](z)
                    if name in self.refiners:
                        y = self.refiners[name](y)
                    out = self.encoders[name](x).float().sum() + y.float().sum()
                    torch.autograd.grad(out, [x, z, *params], allow_unused=True)
        torch.cuda.synchronize(device)

    def _cnn_tokens(self, samples, entry):
        from torch.profiler import record_function
        with record_function("tok/cnn_encode"):
            return self._cnn_tokens_impl(samples, entry)

    def _cnn_tokens_impl(self, samples, entry):
        key = self.stem_name(entry)
        if not samples:
            raise ValueError('encoding requires at least one observation')
        expected = (entry.in_channels, *entry.canvas)
        for sample in samples:
            if 'input' not in sample or 'mask' not in sample:
                raise ValueError('encoding requires both normalized input and an explicit observation mask')
            x, observed = sample["input"], sample["mask"]
            if tuple(x.shape) != expected or observed.shape != x.shape or observed.dtype != torch.bool:
                raise ValueError(f"{entry.key}: expected signal/mask {expected}, got {x.shape}/{observed.shape}")
        x = torch.stack([sample["input"] for sample in samples])
        token_mask, grid = cell_any_mask(torch.stack([sample["mask"] for sample in samples]).any(1), entry.patch)
        # One host synchronisation for the whole batch instead of two per window.
        bad = torch.stack([(~torch.isfinite(x)).flatten(1).any(1), ~token_mask.any(1)])
        if bool(bad.any()):
            if bool(bad[0].any()):
                raise ValueError('normalized input canvas must be finite; missing values use zero and mask=false')
            raise ValueError(f"{entry.key}: empty observation")
        tokens = []
        calls = self._cnn_calls(entry, token_mask, grid)
        fast = getattr(self, "cnn_index_fastpath", False)
        if fast:
            all_sid, all_flat = token_mask.nonzero(as_tuple=True)           # one sync for the whole batch
            bounds = [0, *torch.cumsum(token_mask.sum(1), 0).tolist()]
        for index, crop in calls:
            start, stop = index[0], index[-1] + 1
            contiguous = index == list(range(start, stop))
            if contiguous:
                part, mask = x[start:stop], token_mask[start:stop]
            else:
                rows = _device_long(index, x.device) if fast else torch.tensor(index, device=x.device)
                part, mask = x.index_select(0, rows), token_mask.index_select(0, rows)
            if crop is not None:  # per_window_valid_crop_v1: bottom/right of the valid region only
                part = part[..., :crop[0] * entry.patch[0], :crop[1] * entry.patch[1]].contiguous()
                mask = mask.view(-1, *grid)[:, :crop[0], :crop[1]].reshape(len(index), -1)
            if getattr(self, "cnn_channels_last", False) and part.ndim == 4:
                part = part.contiguous(memory_format=torch.channels_last)
            gather = None
            if fast and contiguous:
                seg = slice(bounds[start], bounds[stop])
                flat = all_flat[seg]
                if crop is not None:   # full-grid position -> position on the cropped grid (row-major kept)
                    flat = (flat // grid[1]) * crop[1] + flat % grid[1]
                gather = (all_sid[seg] - start, flat)
            elif fast:
                # Execution only: a call whose windows are not consecutive (crop-size order) takes its
                # windows' segments of the batch's valid positions in call order -- the same tokens in the same
                # order as dense[mask] -- without a boolean-mask sync or a pageable index copy per call.
                flat = torch.cat([all_flat[bounds[i]:bounds[i + 1]] for i in index])
                if crop is not None:
                    flat = (flat // grid[1]) * crop[1] + flat % grid[1]
                sizes_ = [bounds[i + 1] - bounds[i] for i in index]
                sid = torch.repeat_interleave(torch.arange(len(index), device=x.device), _device_long(sizes_, x.device),
                                              output_size=sum(sizes_))
                gather = (sid, flat)
            def encode_part(value, encoder=self.encoders[key], mask=mask, gather=gather):
                dense = encoder(value)
                if dense.shape[1] != mask.shape[1]:
                    raise ValueError("CNN output does not match the registered token grid")
                return dense[mask] if gather is None else dense[gather[0], gather[1]]
            if self.grad_checkpointing and self.cnn_outer_checkpoint and torch.is_grad_enabled():
                tokens.append(checkpoint(encode_part, part, use_reentrant=False))
            else:
                tokens.append(encode_part(part))
        tokens = torch.cat(tokens)
        order = [i for index, _ in calls for i in index]
        if order != list(range(len(samples))):
            # Calls ran in crop-size order: put the windows' tokens back in sample-major order.
            counts = [bounds[i + 1] - bounds[i] for i in range(len(samples))] if fast else token_mask.sum(1).tolist()
            pieces = dict(zip(order, tokens.split([counts[i] for i in order])))
            tokens = torch.cat([pieces[i] for i in range(len(samples))])
        return tokens_from_mask(tokens, token_mask, grid)

    def _encode_features(self, samples, entry, *, depths=None, cnn_fp32=False):
        if cnn_fp32:
            # Public-encode precision policy (asset contract v8): only the CNN stem is
            # forced to FP32 here. The alignment, RoPE, CLS, the 24 transformer blocks and
            # the encoder norm stay under the caller's autocast; the quantization
            # projection and quantizer keep their pre-existing explicit FP32 scope (see
            # ``encode``/``forward``), which is why the v8 spec names them separately.
            with cnn_fp32_context(samples[0]["input"].device):
                valid = self._cnn_tokens(samples, entry)
        else:
            valid = self._cnn_tokens(samples, entry)
        coords, bases = _rope_args(entry, valid.coords)
        for axis, size in enumerate(entry.position_capacity):
            if bool((valid.coords[:, axis] >= size).any()):
                raise ValueError(f"{entry.key}: coordinates exceed position_capacity")
        layout, prefix_rows, token_rows = valid.layout.with_prefix(1)
        seq = valid.tokens.new_empty((layout.total, 1024))
        seq[prefix_rows] = self.cls_tokens[self.stem_name(entry)].to(seq.dtype)
        seq[token_rows] = valid.tokens
        seq = self.shared_encoder_norm_pre(seq)
        cos, sin = rope_from_coords(coords, 64, bases, dtype=seq.dtype)
        cos, sin = identity_rope_rows(cos, sin, prefix_rows, layout.total)
        features = []
        from torch.profiler import record_function
        _rf = record_function("tok/encoder_blocks"); _rf.__enter__()
        for i, block in enumerate(self.shared_encoder_blocks):
            run = self._block_forward(block)
            if self.transformer_checkpoint and torch.is_grad_enabled() and self._recompute_block(i):
                seq = checkpoint(run, seq, layout, cos, sin, "auto", use_reentrant=False)
            else:
                seq = run(seq, layout, cos, sin, "auto")
            if depths is not None and i in depths:
                features.append((seq, layout))  # GAN heads include each sample's CLS.
            if depths is not None and i == max(depths):
                _rf.__exit__(None, None, None)
                return features
        _rf.__exit__(None, None, None)
        return valid.with_tokens(self.shared_encoder_norm(seq)[token_rows])

    def _decode_features(self, valid, entry):
        from torch.profiler import record_function
        with record_function("tok/decode"):
            return self._decode_features_impl(valid, entry)

    def _decode_features_impl(self, valid, entry):
        x = self.shared_decoder_norm_pre(valid.tokens)
        coords, bases = _rope_args(entry, valid.coords)
        cos, sin = rope_from_coords(coords, 64, bases, dtype=x.dtype)
        for i, block in enumerate(self.shared_decoder_blocks):
            run = self._block_forward(block)
            if self.transformer_checkpoint and torch.is_grad_enabled() and self._recompute_block(i):
                x = checkpoint(run, x, valid.layout, cos, sin, "auto", use_reentrant=False)
            else:
                x = run(x, valid.layout, cos, sin, "auto")
        x = self.shared_decoder_norm(x)
        key = self.stem_name(entry)
        bounds = valid.layout.cu_seqlens.tolist()  # tokens are sample-major
        outputs = [None] * valid.batch_size
        for index, crop in self._cnn_calls(entry, valid.token_mask, valid.grid_shape):
            start, stop = index[0], index[-1] + 1
            fast_d = getattr(self, "cnn_index_fastpath", False)
            contiguous = index == list(range(start, stop))
            if contiguous:
                values, part_mask = x[bounds[start]:bounds[stop]], valid.token_mask[start:stop]
            else:
                values = torch.cat([x[bounds[i]:bounds[i + 1]] for i in index])
                part_mask = (None if fast_d else
                             valid.token_mask.index_select(0, torch.tensor(index, device=x.device)))
            scatter = None
            if fast_d:
                cgrid = tuple(crop) if crop is not None else tuple(valid.grid_shape)
                if contiguous:
                    seg = slice(bounds[start], bounds[stop])
                    coords = valid.coords[seg]
                    sid = valid.layout.sample_ids[seg] - start
                else:
                    # Execution only: non-consecutive windows -- their coordinates in call order, the
                    # same scatter as tokens_from_mask(values, mask, grid).to_dense() without its syncs.
                    coords = torch.cat([valid.coords[bounds[i]:bounds[i + 1]] for i in index])
                    sizes_ = [bounds[i + 1] - bounds[i] for i in index]
                    sid = torch.repeat_interleave(torch.arange(len(index), device=x.device),
                                                  _device_long(sizes_, x.device), output_size=sum(sizes_))
                flat = torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device)
                for axis, width in enumerate(cgrid):
                    flat = flat * int(width) + coords[:, axis]
                scatter = (sid, flat, len(index), cgrid)
            def decode_part(values, mask=part_mask, grid=valid.grid_shape, crop=crop, scatter=scatter):
                if scatter is not None:   # cnn_index_fastpath: tokens_from_mask(...).to_dense() without syncs
                    sid, flat, n, grid = scatter
                    dense = values.new_full((n, math.prod(grid), *values.shape[1:]), 0.0)
                    dense[sid, flat] = values
                else:
                    if crop is not None:  # per_window_valid_crop_v1, see _cnn_calls
                        mask = mask.view(-1, *grid)[:, :crop[0], :crop[1]].reshape(mask.shape[0], -1)
                        grid = tuple(crop)
                    part = tokens_from_mask(values, mask, grid)
                    dense = part.to_dense()
                axes = [0, len(grid)+1, *range(1, len(grid)+1)]
                canvas = dense.reshape(dense.shape[0], *grid, 1024).permute(*axes)
                # channels_last: the permuted (B, H, W, C) grid already is NHWC, no copy (execution only)
                canvas = (canvas.contiguous(memory_format=torch.channels_last)
                          if getattr(self, "cnn_channels_last", False) and canvas.ndim == 4 else canvas.contiguous())
                y = self.decoders[key](canvas)
                if key in self.refiners:
                    y = self.refiners[key](y)
                if crop is not None:  # zeros back to the registered canvas
                    y = F.pad(y, (0, entry.canvas[1] - y.shape[-1], 0, entry.canvas[0] - y.shape[-2]))
                return y
            if self.grad_checkpointing and self.cnn_outer_checkpoint and torch.is_grad_enabled():
                y = checkpoint(decode_part, values, use_reentrant=False)
            else:
                y = decode_part(values)
            for i, window in zip(index, y.unbind(0)):
                outputs[i] = window
        return outputs

    def forward(self, entry_key: str, samples: list[dict]):
        entry = self.entries[entry_key]
        return self._forward_entry(entry, samples)

    def discriminator_groups(self, entry_key, samples):
        return [(list(range(len(samples))), self.entries[entry_key], samples)]

    def _forward_entry(self, entry, samples):
        from torch.profiler import record_function   # profiler ranges only (no effect when not profiling)
        valid = self._encode_features(samples, entry)
        with record_function("tok/quant"), torch.autocast(device_type=valid.tokens.device.type, enabled=False):
            z = self.quant_proj.forward_varlen(valid.tokens.float(), valid.layout)
            quantized, vq_loss, usage = self.quantizer(z.unsqueeze(0))
            post = self.post_quant_proj.forward_varlen(quantized[0], valid.layout)
        # Keep the decoder residual stream FP32 in both training and ID-only
        # reconstruction. Autocast still runs eligible operations in BF16.
        decoded = self._decode_features(valid.with_tokens(post), entry)
        # Execution only: one masked multiply over the window-major stack instead of
        # one per window; the per-window views are the same tensors as before.
        stacked = torch.stack(decoded)
        if tuple(stacked.shape[1:]) != (entry.in_channels, *entry.canvas):
            raise ValueError(f"{entry.key}: reconstructed shape {tuple(stacked.shape[1:])} differs from registry")
        stacked = stacked * torch.stack([s["mask"] for s in samples])
        return {"reconstruction": list(stacked.unbind(0)), "reconstruction_stacked": stacked,
                "vq_loss": vq_loss, "usage": usage, "n_tokens": valid.tokens.shape[0]}

    @torch.no_grad()
    @ieee_matmul
    def encode(self, entry_key, samples, *, auto_chunk=False, return_encoder_features=False):
        return self._encode_entry(self.entries[entry_key], samples, auto_chunk=auto_chunk,
                                  return_encoder_features=return_encoder_features)

    def _encode_entry(self, entry, samples, *, auto_chunk=False, return_encoder_features=False):
        original_samples = samples
        chunks = None
        if auto_chunk:
            if entry.layout != "grid_2d":
                raise ValueError("auto_chunk splits only grid_2d rows")
            chunk_samples, chunks = [], []
            for sample_index, sample in enumerate(samples):
                x, mask = sample["input"], sample["mask"]
                if x.ndim != 3 or x.shape[0] != entry.in_channels or x.shape[-1] != entry.canvas[-1] or mask.shape != x.shape:
                    raise ValueError("auto_chunk requires normalized rows on the registered time canvas")
                if not mask.any():
                    raise ValueError("auto_chunk cannot encode an empty observation")
                for start in range(0, x.shape[1], entry.canvas[0]):
                    stop = min(start+entry.canvas[0], x.shape[1])
                    if not mask[:, start:stop].any():
                        continue
                    padding = entry.canvas[0]-(stop-start)
                    chunk_samples.append(dict(sample, input=F.pad(x[:, start:stop], (0,0,0,padding)),
                                              mask=F.pad(mask[:, start:stop], (0,0,0,padding))))
                    chunks.append(dict(sample=sample_index,start=start,stop=stop))
            samples = chunk_samples
        if not samples:
            raise ValueError('encoding requires at least one observation')
        # Encode FP32 windows individually so batch shape cannot change the selected IDs.
        if (len(samples) > 1 and not torch.is_autocast_enabled(samples[0]["input"].device.type)
                and not any(s.get('static_response_policy') for s in original_samples)):
            return _join_encoded([self._encode_entry(entry, [s], return_encoder_features=return_encoder_features)
                                  for s in samples], chunks)
        # Public-encode precision policy (asset contract v8). Every rule is encode-only and
        # bounded by the ``ieee_matmul`` lock this method already holds:
        #   * the CNN stem alone is forced to FP32 for every caller, FP32 or BF16, and its
        #     cuDNN convolutions are pinned off TF32 inside that same stem scope;
        #   * attention uses math SDPA. Batch shape may still affect MLP and GEMM output.
        # The transformer keeps the caller's autocast; the quantization projection and
        # quantizer keep their pre-existing explicit FP32 scope below; ``decode`` and
        # training ``forward`` never enter either context. The SDPA pin uses process-global
        # flags, so the ieee lock's serialization requirement applies to it too: no
        # concurrent training or global-policy change in this process.
        policy = encode_precision_policy()
        with sdpa_policy_context(policy['sdpa_backend']):
            valid = self._encode_features(samples, entry, cnn_fp32=policy['cnn_force_float32'])
            with torch.autocast(device_type=valid.tokens.device.type, enabled=False):
                z = self.quant_proj.forward_varlen(valid.tokens.float(), valid.layout)
                ids = self.quantizer.f_to_idx(z.unsqueeze(0))[0].T.contiguous()
        result = {"ids": ids, "token_mask": valid.token_mask, "grid": valid.grid_shape,
                  "prequant": z, "coordinates": valid.coords,
                  "sample_ids": valid.layout.sample_ids, "cu_seqlens": valid.layout.cu_seqlens}
        if return_encoder_features:
            result["encoder_features"] = valid.tokens
        if any(s.get('static_response_policy') for s in original_samples):
            from brainmu_tokenizer_v2._vendor.data.static_response import POLICY
            for sample in original_samples:
                if sample.get('static_response_policy'):
                    if not sample.get('static_identity', {}).get('response_uid'):
                        raise ValueError('static encoding requires response identity')
                    # transform already resolves and verifies source/image
                    # evidence; this boundary enforces the neural representation.
                    if sample['static_response_policy'] != POLICY or sample.get('n_time') != 1 or (
                            sample['mask'][...,1:].any() or sample['input'][...,1:].any()):
                        raise ValueError('static encoding requires exactly one independently padded response')
            result['responses'] = [{k:s[k] for k in ('static_identity','statistics_id','positions',
                'qualified_mapping','static_cell_range','row_offset') if k in s} for s in original_samples]
            if any(s.get('static_response_policy') and bool((valid.coords[valid.sample_ids==i,-1]!=0).any())
                   for i,s in enumerate(samples)):
                raise ValueError('static response index cannot be a temporal coordinate')
        if chunks is not None:
            result["row_chunks"] = chunks
        return result

    @torch.no_grad()
    @ieee_matmul
    def decode(self, entry_key, encoded, masks):
        return self._decode_entry(self.entries[entry_key], encoded, masks)

    def _decode_entry(self, entry, encoded, masks):
        ids, mask, grid = encoded["ids"], encoded["token_mask"], encoded["grid"]
        with torch.autocast(device_type=ids.device.type, enabled=False):
            values = self.quantizer.idx_to_f(ids.T.unsqueeze(0))[0]
            valid = tokens_from_mask(values, mask, grid)
            post = self.post_quant_proj.forward_varlen(values, valid.layout)
        result = self._decode_features(valid.with_tokens(post), entry)
        chunks = encoded.get("row_chunks")
        original_masks = masks
        if chunks is not None:
            masks = [F.pad(masks[c["sample"]][:,c["start"]:c["stop"]],
                           (0,0,0,entry.canvas[0]-(c["stop"]-c["start"]))) for c in chunks]
        values = []
        for x, m in zip(result, masks, strict=True):
            slots = [x[i].float().clamp(max=6).exp() if
                     (entry.slots[i].activation if entry.slots else entry.activation) == "exp" else x[i].float()
                     for i in range(entry.in_channels)]
            values.append(torch.stack(slots)*m)
        if chunks is not None:
            stitched = [torch.zeros_like(m,dtype=torch.float32) for m in original_masks]
            for x,c in zip(values,chunks,strict=True):
                stitched[c["sample"]][:,c["start"]:c["stop"]] = x[:,:c["stop"]-c["start"]]
            return stitched
        return values

    def encoding_spec(self, *, contract=None):
        """Declared encoding contract of this class.

        ``contract`` may name a supported legacy contract so a reviewed migration can
        re-derive the exact source document. It defaults to the instance asset contract
        and never mutates class, instance or process state. The structure is part of
        the contract: a v1-block model has no v11 document and a v3-block model has no
        legacy (v6/v7/v8) document.
        """
        contract = contract or self.asset_contract
        architecture = getattr(self, 'architecture', None)
        v3 = architecture is not None and architecture['contract'] == 'tokenizer_architecture_v3'
        if (contract == ASSET_CONTRACT) != v3:
            raise ValueError(f'{contract!r} does not describe this model structure '
                             f'({architecture["contract"] if architecture else "tokenizer_architecture_v1"})')
        return encoding_spec(self.species, contract=contract, entries=self.entries,
                             geometry=getattr(self, 'geometry', None),
                             architecture=architecture if v3 else None)
