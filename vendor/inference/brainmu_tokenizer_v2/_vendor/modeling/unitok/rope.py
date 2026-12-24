"""Axial Rotary Positional Embedding (RoPE) utilities for the tokenizer.

Design goals
------------
* Token-level, parameter-free positional encoding for EEG / MEG (2D) and
  fMRI (4D), so the shared SigLIP2 backbone sees consistent *relative*
  position signals across modalities.
* Works with variable grid sizes at runtime (no fixed learnable pos table,
  no bilinear interpolation).
* Compatible with ``torch.utils.checkpoint(..., use_reentrant=False)``: all
  RoPE context (``cos`` / ``sin`` / ``num_prefix``) is passed through the
  block forward signature, so backward recomputation replays the correct
  tensors even when several modalities are run back-to-back with gradient
  checkpointing enabled.
* ``RopeBlock`` wraps an existing timm ViT block by **re-assigning** its
  submodules, so ``state_dict`` keys remain identical to the unwrapped block
  (``blocks.{i}.attn.qkv.weight`` etc.), preserving checkpoint compatibility.
* When ``rope_cos`` / ``rope_sin`` are ``None`` at forward time, ``RopeBlock``
  is numerically equivalent to the original block — allowing it to be used
  even for modalities that stay on the legacy dense/factored PE path.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from .compat import normalize_axial_rope_scaling

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "build_axial_rope_freqs",
    "apply_axial_rope",
    "RopeBlock",
    "wrap_blocks_with_rope",
    "AxialRopeCache",
]


def build_axial_rope_freqs(
    grid_shape: Sequence[int],
    head_dim: int,
    bases: Optional[Sequence[float]] = None,
    train_grid_shape: Optional[Sequence[int]] = None,
    rope_scaling: str = "none",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin)`` tables for an axial RoPE on a K-D grid.

    The per-head dimension is split evenly across the ``K`` axes; inside each
    axis the rotation is applied pair-wise on the first half / second half of
    that segment, following the LLaMA convention.

    Args:
        grid_shape: ``K`` positive integers (e.g. ``(H, W)`` for 2D or
            ``(T, X, Y, Z)`` for 4D).
        head_dim: Per-head dimension of the attention layer. Must be
            divisible by ``2 * K``.
        bases: Per-axis base frequency. Defaults to ``(10000.,) * K``.
        train_grid_shape: Ignored legacy metadata, retained for call compatibility.
        rope_scaling: Retired option; only None or 'none' is accepted.
        device: Target device for the returned tables.
        dtype: Target dtype for the returned tables (typically the block
            activation dtype; the math itself is computed in fp32 for
            numerical stability).

    Returns:
        ``(cos, sin)`` each of shape ``(N, head_dim // 2)`` where
        ``N = prod(grid_shape)``. Tokens are laid out in row-major order
        ``(i_1, i_2, ..., i_K)`` matching ``tensor.reshape(-1, ...)``.
    """
    normalize_axial_rope_scaling(rope_scaling)
    if not grid_shape:
        raise ValueError("grid_shape must be non-empty")
    axes = tuple(int(s) for s in grid_shape)
    if any(s <= 0 for s in axes):
        raise ValueError(f"grid_shape must have positive entries, got {axes}")

    k = len(axes)
    if head_dim % (2 * k) != 0:
        raise ValueError(
            f"head_dim={head_dim} must be divisible by 2*K={2 * k} for axial RoPE "
            f"over {k} axes"
        )
    if bases is None:
        bases = (10000.0,) * k
    bases_t = tuple(float(b) for b in bases)
    if len(bases_t) != k:
        raise ValueError(f"len(bases)={len(bases_t)} must equal K={k}")

    d_axis_half = head_dim // (2 * k)

    axis_thetas = []
    for axis_idx, n in enumerate(axes):
        base = bases_t[axis_idx]
        idx = torch.arange(d_axis_half, device=device, dtype=torch.float32)
        inv_freq = base ** (-idx / d_axis_half)
        pos = torch.arange(n, device=device, dtype=torch.float32)
        theta_i = pos[:, None] * inv_freq[None, :]
        axis_thetas.append(theta_i)

    expanded = []
    for axis_idx, theta_i in enumerate(axis_thetas):
        broadcast_shape = [1] * k + [d_axis_half]
        broadcast_shape[axis_idx] = axes[axis_idx]
        theta_i = theta_i.view(*broadcast_shape)
        theta_i = theta_i.expand(*axes, d_axis_half)
        expanded.append(theta_i)

    theta = torch.cat(expanded, dim=-1).reshape(-1, head_dim // 2).contiguous()
    return theta.cos().to(dtype=dtype), theta.sin().to(dtype=dtype)


class AxialRopeCache:
    """Small LRU-ish cache for ``(cos, sin)`` tables.

    The cache keys the grid, head dimension, bases, device and dtype.
    Legacy training-grid metadata has no numerical effect and is not keyed.
    Not a ``nn.Module`` member-holder so the tables never enter ``state_dict``.
    The cache survives between forwards but is automatically rebuilt when the
    key changes (e.g. AMP dtype flips, variable EEG packing grids, etc.).
    """

    def __init__(self, max_entries: int = 16):
        self._cache: dict = {}
        self._order: list = []
        self._max_entries = int(max_entries)

    def get(
        self,
        grid_shape: Sequence[int],
        head_dim: int,
        bases: Sequence[float],
        device: torch.device,
        dtype: torch.dtype,
        train_grid_shape: Optional[Sequence[int]] = None,
        rope_scaling: str = "none",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normalize_axial_rope_scaling(rope_scaling)
        key = (
            tuple(int(s) for s in grid_shape),
            int(head_dim),
            tuple(float(b) for b in bases),
            str(device),
            str(dtype),
        )
        hit = self._cache.get(key)
        if hit is not None:
            try:
                self._order.remove(key)
            except ValueError:
                pass
            self._order.append(key)
            return hit

        cos, sin = build_axial_rope_freqs(
            grid_shape,
            head_dim,
            bases=bases,
            device=device,
            dtype=dtype,
        )
        self._cache[key] = (cos, sin)
        self._order.append(key)
        while len(self._order) > self._max_entries:
            oldest = self._order.pop(0)
            self._cache.pop(oldest, None)
        return cos, sin

    def clear(self) -> None:
        self._cache.clear()
        self._order.clear()


def apply_axial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_prefix_tokens: int = 1,
) -> torch.Tensor:
    """Rotate the last ``N - num_prefix_tokens`` tokens of ``x`` with RoPE.

    The first ``num_prefix_tokens`` tokens (typically the CLS token, or
    CLS + registers) are passed through unchanged.

    Args:
        x: Shape ``(B, H, N, D)`` — attention queries or keys **after**
            any q-norm / k-norm.
        cos, sin: Shape ``(N_patch, D // 2)`` where
            ``N_patch = N - num_prefix_tokens``. They will be cast to
            ``x.dtype`` internally.
        num_prefix_tokens: Number of leading tokens to leave unrotated.

    Returns:
        Tensor of the same shape as ``x``.
    """
    if num_prefix_tokens < 0:
        raise ValueError(f"num_prefix_tokens must be >= 0, got {num_prefix_tokens}")

    n_total = x.shape[-2]
    if n_total <= num_prefix_tokens:
        return x

    d = x.shape[-1]
    half = d // 2

    x_prefix = x[..., :num_prefix_tokens, :]
    x_patch = x[..., num_prefix_tokens:, :]

    n_patch = x_patch.shape[-2]
    if cos.shape[0] != n_patch or sin.shape[0] != n_patch:
        raise ValueError(
            "RoPE cos/sin length mismatch: "
            f"expected {n_patch}, got cos={tuple(cos.shape)} sin={tuple(sin.shape)}"
        )
    if cos.shape[-1] != half or sin.shape[-1] != half:
        raise ValueError(
            f"RoPE cos/sin last dim must equal D/2={half}, "
            f"got cos={tuple(cos.shape)} sin={tuple(sin.shape)}"
        )

    x1 = x_patch[..., :half]
    x2 = x_patch[..., half:]
    cos_b = cos.to(dtype=x_patch.dtype).view(1, 1, n_patch, half)
    sin_b = sin.to(dtype=x_patch.dtype).view(1, 1, n_patch, half)
    x_rot = torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)
    return torch.cat([x_prefix, x_rot], dim=-2)


class RopeBlock(nn.Module):
    """Wrap a timm ViT block so its attention can apply axial RoPE to q/k.

    The wrapper **re-binds** the original block's submodules to itself so that
    ``state_dict`` keys remain identical to the unwrapped block. When called
    without RoPE tensors it is numerically equivalent to the original block.
    """

    def __init__(self, block: nn.Module):
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.ls1 = block.ls1
        self.drop_path1 = block.drop_path1
        self.norm2 = block.norm2
        self.mlp = block.mlp
        self.ls2 = block.ls2
        self.drop_path2 = block.drop_path2

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        num_rope_prefix: int = 1,
    ) -> torch.Tensor:
        if rope_cos is None or rope_sin is None:
            x = x + self.drop_path1(
                self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask))
            )
        else:
            x = x + self.drop_path1(
                self.ls1(
                    self._rope_attn(
                        self.norm1(x),
                        attn_mask,
                        rope_cos,
                        rope_sin,
                        num_rope_prefix,
                    )
                )
            )
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

    def _rope_attn(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        num_rope_prefix: int,
    ) -> torch.Tensor:
        a = self.attn
        b, n, _ = x.shape
        qkv = a.qkv(x).reshape(b, n, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = a.q_norm(q), a.k_norm(k)

        q = apply_axial_rope(q, rope_cos, rope_sin, num_rope_prefix)
        k = apply_axial_rope(k, rope_cos, rope_sin, num_rope_prefix)

        if getattr(a, "fused_attn", False):
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=a.attn_drop.p if self.training else 0.0,
            )
        else:
            q_scaled = q * a.scale
            attn = q_scaled @ k.transpose(-2, -1)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn = attn.masked_fill(~attn_mask, float("-inf"))
                else:
                    attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            attn = a.attn_drop(attn)
            out = attn @ v

        out = out.transpose(1, 2).reshape(b, n, a.attn_dim)
        out = a.norm(out)
        out = a.proj(out)
        out = a.proj_drop(out)
        return out


    # ------------------------------------------------------------------
    # Padding-free (variable-length) path, design v3.
    # ------------------------------------------------------------------
    def forward_varlen(
        self,
        x: torch.Tensor,
        layout,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        attn_backend: str = "auto",
    ) -> torch.Tensor:
        """Block forward over flat ``(N, D)`` valid tokens of several samples.

        ``layout`` is a :class:`modeling.unitok.varlen.VarlenLayout`; ``rope_cos``
        / ``rope_sin`` are per-token tables ``(N, head_dim // 2)`` (or ``None``
        for no RoPE). Numerically this equals the dense block on each sample
        with padded keys masked, because LayerNorm/MLP/QKV are per token and
        attention is segment-local.
        """
        attn_out = self._rope_attn_varlen(self.norm1(x), layout, rope_cos, rope_sin, attn_backend)
        x = x + self._drop_path_varlen(self.drop_path1, self.ls1(attn_out), layout)
        x = x + self._drop_path_varlen(self.drop_path2, self.ls2(self.mlp(self.norm2(x))), layout)
        return x

    def _drop_path_varlen(self, drop_path: nn.Module, x: torch.Tensor, layout) -> torch.Tensor:
        drop_prob = float(getattr(drop_path, "drop_prob", 0.0) or 0.0)
        if isinstance(drop_path, nn.Identity) or drop_prob == 0.0 or not self.training:
            return x
        # timm DropPath samples one keep decision per *sample*; replicate it per
        # token through the sample ids instead of per flat row.
        keep_prob = 1.0 - drop_prob
        keep = x.new_empty((layout.batch_size, 1)).bernoulli_(keep_prob)
        if keep_prob > 0.0 and getattr(drop_path, "scale_by_keep", True):
            keep = keep / keep_prob
        return x * keep[layout.sample_ids]

    def _rope_attn_varlen(
        self,
        x: torch.Tensor,
        layout,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        attn_backend: str,
    ) -> torch.Tensor:
        from .varlen import apply_rope_varlen, varlen_attention

        a = self.attn
        n = x.shape[0]
        qkv = a.qkv(x).reshape(n, 3, a.num_heads, a.head_dim)
        q, k, v = qkv.unbind(1)
        q, k = a.q_norm(q), a.k_norm(k)
        if rope_cos is not None and rope_sin is not None:
            q = apply_rope_varlen(q, rope_cos, rope_sin)
            k = apply_rope_varlen(k, rope_cos, rope_sin)
        out = varlen_attention(
            q, k, v, layout,
            dropout_p=a.attn_drop.p if self.training else 0.0,
            backend=attn_backend,
        )
        out = out.reshape(n, a.attn_dim)
        out = a.norm(out)
        out = a.proj(out)
        out = a.proj_drop(out)
        return out


def wrap_blocks_with_rope(blocks: nn.Module) -> nn.Sequential:
    """Wrap every child block of ``blocks`` into a :class:`RopeBlock`.

    The returned ``nn.Sequential`` preserves the original iteration order and
    child naming (``'0'``, ``'1'``, ...), so resulting ``state_dict`` keys
    of the form ``shared_encoder_blocks.{i}.attn.qkv.weight`` stay unchanged.
    """
    wrapped = [RopeBlock(b) for b in blocks]
    return nn.Sequential(*wrapped)
