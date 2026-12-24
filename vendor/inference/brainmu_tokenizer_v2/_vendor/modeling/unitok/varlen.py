"""Padding-free (variable-length) token sets for the shared neural tokenizer.

Invalid patches are never materialized as tokens.
Every sample contributes only its valid tokens, concatenated into one flat
``(N, D)`` tensor with ``cu_seqlens`` segment boundaries.  Per-token modules
(LayerNorm, MLP, QKV, quantizer, post-quant projection) run on the flat
tensor unchanged; only attention needs the segment boundaries.  RoPE is
computed from each token's own grid coordinates, so positions are identical
to the dense row-major tables.  The single place a zero token exists is the
decoder canvas that is scattered before the convolutional upsampling.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:  # FlashAttention is optional.
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:  # pragma: no cover - depends on the runtime image
    _flash_attn_varlen_func = None


__all__ = [
    "VarlenLayout",
    "VarlenTokens",
    "gather_valid_tokens",
    "tokens_from_mask",
    "cell_any_mask",
    "unravel_index",
    "rope_from_coords",
    "apply_rope_varlen",
    "varlen_attention",
    "flash_varlen_available",
]


#: Set by the Tokenizer (model_runtime ``attn_flash_autocast``, execution only; default off = previous behaviour).
FLASH_UNDER_AUTOCAST = False


def flash_varlen_available(tensor: Optional[torch.Tensor] = None) -> bool:
    if _flash_attn_varlen_func is None:
        return False
    if tensor is None:
        return True
    return tensor.is_cuda and tensor.dtype in (torch.float16, torch.bfloat16)


@dataclass(frozen=True)
class VarlenLayout:
    """Segment boundaries of one flat token tensor."""

    cu_seqlens: torch.Tensor  # (B+1,) int32, cu_seqlens[b] = first row of sample b
    max_seqlen: int
    sample_ids: torch.Tensor  # (N,) long
    batch_size: int

    @property
    def total(self) -> int:
        return int(self.sample_ids.shape[0])

    @property
    def counts(self) -> torch.Tensor:
        return (self.cu_seqlens[1:] - self.cu_seqlens[:-1]).long()

    def positions(self) -> torch.Tensor:
        """Row position of every token inside its own segment."""
        starts = self.cu_seqlens[:-1].long()
        return torch.arange(self.total, device=self.sample_ids.device) - starts[self.sample_ids]

    def with_prefix(self, prefix_per_sample: int = 1) -> Tuple["VarlenLayout", torch.Tensor, torch.Tensor]:
        """Layout after inserting ``prefix_per_sample`` rows at every segment start.

        Returns ``(layout, prefix_rows, token_rows)`` where ``prefix_rows`` are
        the row indexes of the inserted rows (sample-major) and ``token_rows``
        the new row of every original token.
        """
        b = self.batch_size
        device = self.sample_ids.device
        shift = torch.arange(b + 1, device=device, dtype=self.cu_seqlens.dtype) * prefix_per_sample
        cu = self.cu_seqlens + shift
        starts = cu[:-1].long()
        prefix_rows = (starts[:, None] + torch.arange(prefix_per_sample, device=device)[None, :]).reshape(-1)
        token_rows = torch.arange(self.total, device=device) + (self.sample_ids + 1) * prefix_per_sample
        sample_ids = torch.cat([
            torch.arange(b, device=device).repeat_interleave(prefix_per_sample), self.sample_ids
        ])
        order = torch.cat([prefix_rows, token_rows]).argsort()
        layout = VarlenLayout(cu, int(self.max_seqlen) + prefix_per_sample, sample_ids[order], b)
        return layout, prefix_rows, token_rows


@dataclass
class VarlenTokens:
    """Valid tokens of a batch, in sample-major then row-major grid order."""

    tokens: torch.Tensor  # (N, D)
    coords: torch.Tensor  # (N, K) long grid coordinates
    layout: VarlenLayout
    grid_shape: Tuple[int, ...]
    token_mask: torch.Tensor  # (B, L) bool, same order as ``tokens``

    @property
    def batch_size(self) -> int:
        return self.layout.batch_size

    @property
    def sample_ids(self) -> torch.Tensor:
        return self.layout.sample_ids

    @property
    def counts(self) -> torch.Tensor:
        return self.layout.counts

    def flat_index(self) -> torch.Tensor:
        flat = torch.zeros(self.coords.shape[0], dtype=torch.long, device=self.coords.device)
        for axis, width in enumerate(self.grid_shape):
            flat = flat * int(width) + self.coords[:, axis]
        return flat

    def with_tokens(self, tokens: torch.Tensor) -> "VarlenTokens":
        if tokens.shape[0] != self.tokens.shape[0]:
            raise ValueError("replacement tokens must keep the valid-token count")
        return replace(self, tokens=tokens)

    def to_dense(self, values: Optional[torch.Tensor] = None, fill: float = 0.0) -> torch.Tensor:
        """Scatter ``values`` (default: ``tokens``) onto the ``(B, L, D)`` canvas.

        Design v3: this is the only place zero tokens are created, and only
        immediately before a convolutional stage or for dense consumers.
        """
        values = self.tokens if values is None else values
        length = prod(self.grid_shape)
        canvas = values.new_full((self.batch_size, length, *values.shape[1:]), fill)
        canvas[self.sample_ids, self.flat_index()] = values
        return canvas


def unravel_index(flat: torch.Tensor, grid_shape: Sequence[int]) -> torch.Tensor:
    coords = []
    remaining = flat
    for width in reversed([int(v) for v in grid_shape]):
        coords.append(remaining % width)
        remaining = remaining // width
    return torch.stack(list(reversed(coords)), dim=-1)


def gather_valid_tokens(dense: torch.Tensor, token_mask: torch.Tensor, grid_shape: Sequence[int],
                        *, require_nonempty: bool = True) -> VarlenTokens:
    """Drop invalid patches physically: ``(B, L, D)`` + mask -> flat valid tokens."""
    if dense.ndim != 3:
        raise ValueError(f"dense tokens must have shape (B, L, D), got {tuple(dense.shape)}")
    grid = tuple(int(v) for v in grid_shape)
    b, length, _ = dense.shape
    if prod(grid) != length:
        raise ValueError(f"grid {grid} does not match token length {length}")
    if token_mask.dtype != torch.bool or tuple(token_mask.shape) != (b, length):
        raise ValueError("token_mask must be a bool tensor of shape (B, L)")
    token_mask = token_mask.to(dense.device)
    counts = token_mask.sum(dim=1)
    if require_nonempty and b > 0 and bool((counts == 0).any().item()):
        raise ValueError("every sample needs at least one valid token in the padding-free layout")
    sample_ids, flat = token_mask.nonzero(as_tuple=True)
    cu_seqlens = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    max_seqlen = int(counts.max().item()) if b > 0 else 0
    layout = VarlenLayout(cu_seqlens, max_seqlen, sample_ids, b)
    return VarlenTokens(dense[sample_ids, flat], unravel_index(flat, grid), layout, grid, token_mask)


def tokens_from_mask(values: torch.Tensor, token_mask: torch.Tensor, grid_shape: Sequence[int],
                     *, require_nonempty: bool = True) -> VarlenTokens:
    """Wrap already-gathered ``(N, D)`` values (sample-major, row-major) with a layout."""
    grid = tuple(int(v) for v in grid_shape)
    b, length = token_mask.shape
    if prod(grid) != length or token_mask.dtype != torch.bool:
        raise ValueError("token_mask must be bool (B, prod(grid))")
    counts = token_mask.sum(dim=1)
    if require_nonempty and b > 0 and bool((counts == 0).any().item()):
        raise ValueError("every sample needs at least one valid token in the padding-free layout")
    sample_ids, flat = token_mask.nonzero(as_tuple=True)
    if values.shape[0] != sample_ids.shape[0]:
        raise ValueError("values do not match the number of valid tokens")
    cu_seqlens = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    max_seqlen = int(counts.max().item()) if b > 0 else 0
    layout = VarlenLayout(cu_seqlens, max_seqlen, sample_ids, b)
    return VarlenTokens(values, unravel_index(flat, grid), layout, grid, token_mask)


def cell_any_mask(mask: torch.Tensor, patch: Sequence[int]) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Token validity from a raw ``(B, *dims)`` mask: valid iff any covered element is valid."""
    patch = tuple(int(p) for p in patch)
    if mask.ndim != len(patch) + 1:
        raise ValueError(f"mask rank {mask.ndim} does not match patch {patch}")
    valid = mask > 0 if mask.dtype != torch.bool else mask
    pads = []
    for size, p in zip(reversed(valid.shape[1:]), reversed(patch)):
        pads.extend([0, (-int(size)) % p])
    valid = F.pad(valid, pads, value=False)
    grid = tuple(int(s) // p for s, p in zip(valid.shape[1:], patch))
    shape = [valid.shape[0]]
    for g, p in zip(grid, patch):
        shape.extend([g, p])
    view = valid.reshape(shape)
    # reduce every patch axis (odd positions) to "any"
    for axis in reversed(range(2, len(shape), 2)):
        view = view.any(dim=axis)
    return view.reshape(valid.shape[0], -1), grid


def rope_from_coords(coords: torch.Tensor, head_dim: int, bases: Sequence[float],
                     dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token axial RoPE tables ``(N, head_dim // 2)``.

    Identical layout to :func:`modeling.unitok.rope.build_axial_rope_freqs`
    (per-axis segments of ``head_dim // (2K)`` in axis order), evaluated only
    at the given coordinates.
    """
    k = int(coords.shape[-1])
    if head_dim % (2 * k) != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by 2*K={2 * k}")
    if len(bases) != k:
        raise ValueError(f"len(bases)={len(bases)} must equal K={k}")
    d_axis_half = head_dim // (2 * k)
    idx = torch.arange(d_axis_half, device=coords.device, dtype=torch.float32)
    parts = []
    pos = coords.to(torch.float32)
    for axis in range(k):
        inv_freq = float(bases[axis]) ** (-idx / d_axis_half)
        parts.append(pos[:, axis : axis + 1] * inv_freq[None, :])
    theta = torch.cat(parts, dim=-1)
    return theta.cos().to(dtype), theta.sin().to(dtype)


def identity_rope_rows(cos: torch.Tensor, sin: torch.Tensor, rows: torch.Tensor,
                       total_rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Insert unrotated (cos=1, sin=0) rows, e.g. for CLS tokens, at ``rows``."""
    full_cos = cos.new_ones(total_rows, cos.shape[-1])
    full_sin = sin.new_zeros(total_rows, sin.shape[-1])
    keep = torch.ones(total_rows, dtype=torch.bool, device=cos.device)
    keep[rows] = False
    full_cos[keep] = cos
    full_sin[keep] = sin
    return full_cos, full_sin


def apply_rope_varlen(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``(N, H, D)`` with per-token tables ``(N, D // 2)``."""
    half = x.shape[-1] // 2
    if cos.shape != (x.shape[0], half) or sin.shape != (x.shape[0], half):
        raise ValueError(
            f"RoPE tables {tuple(cos.shape)} do not match tokens {tuple(x.shape)}"
        )
    x1, x2 = x[..., :half], x[..., half:]
    cos_b = cos.to(x.dtype)[:, None, :]
    sin_b = sin.to(x.dtype)[:, None, :]
    return torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)


def _padded_sdpa(q, k, v, layout: VarlenLayout, dropout_p: float, scale: Optional[float]):
    """Exact fallback: pad to ``(B, max, H, D)`` and mask padded keys."""
    n, h, d = q.shape
    b, m = layout.batch_size, int(layout.max_seqlen)
    pos = layout.positions()
    ids = layout.sample_ids

    def pad(t):
        out = t.new_zeros(b, m, h, d)
        out[ids, pos] = t
        return out.transpose(1, 2)  # (B, H, M, D)

    key_mask = torch.zeros(b, m, dtype=torch.bool, device=q.device)
    key_mask[ids, pos] = True
    out = F.scaled_dot_product_attention(
        pad(q), pad(k), pad(v), attn_mask=key_mask[:, None, None, :],
        dropout_p=dropout_p, scale=scale,
    )
    return out.transpose(1, 2)[ids, pos]


def varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: VarlenLayout,
                     *, dropout_p: float = 0.0, scale: Optional[float] = None,
                     backend: str = "auto") -> torch.Tensor:
    """Segment-local full attention over flat ``(N, H, D)`` q/k/v.

    ``backend='auto'`` uses flash-attn varlen for CUDA fp16/bf16 tensors and
    the exact padded SDPA fallback otherwise (CPU, fp32 quantization scope).
    """
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, v must share shape (N, H, D)")
    if q.shape[0] != layout.total:
        raise ValueError("attention inputs do not match the varlen layout")
    if layout.total == 0:
        return q
    if (backend == "auto" and FLASH_UNDER_AUTOCAST and q.is_cuda and q.dtype == torch.float32
            and _flash_attn_varlen_func is not None and torch.is_autocast_enabled("cuda")):
        # With attn_flash_autocast enabled, under CUDA autocast the padded
        # SDPA fallback casts float32 q/k/v (the q/k norms run in float32) to the autocast dtype anyway and ran
        # cuDNN attention, which built a new graph on the CPU for every new sequence-length set (about 40 ms per
        # call). Cast here and run the same attention with the flash-attn varlen kernel.
        dtype = torch.get_autocast_dtype("cuda")
        if dtype in (torch.float16, torch.bfloat16):
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    use_flash = backend == "flash" or (backend == "auto" and flash_varlen_available(q))
    if use_flash:
        if _flash_attn_varlen_func is None:
            raise RuntimeError("flash-attn varlen kernel is unavailable")
        return _flash_attn_varlen_func(
            q, k, v, layout.cu_seqlens, layout.cu_seqlens, int(layout.max_seqlen), int(layout.max_seqlen),
            dropout_p=dropout_p, softmax_scale=scale, causal=False,
        )
    if backend not in ("auto", "sdpa"):
        raise ValueError(f"unknown varlen attention backend {backend!r}")
    return _padded_sdpa(q, k, v, layout, dropout_p, scale)
