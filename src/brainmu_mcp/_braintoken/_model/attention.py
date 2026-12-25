"""Axial rotary embeddings and self-attention for irregular token grids."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..registry import Entry

WIDTH = 1024
HEADS = 16
HEAD_DIM = WIDTH // HEADS


@dataclass(frozen=True)
class Layout:
    """Positions in a padded batch for a flat, sample-major list of valid tokens."""

    rows: Tensor
    positions: Tensor
    mask: Tensor

    @classmethod
    def from_lengths(cls, lengths: list[int], device: torch.device) -> Layout:
        steps = torch.arange(max(lengths), device=device)
        mask = steps[None, :] < torch.tensor(lengths, device=device)[:, None]
        rows, positions = mask.nonzero(as_tuple=True)
        return cls(rows, positions, mask)

    def pad(self, x: Tensor) -> Tensor:
        values = x.new_zeros(*self.mask.shape, HEADS, HEAD_DIM)
        values[self.rows, self.positions] = x
        return values.transpose(1, 2)

    def attend(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        # Each sample attends only to its own observed cells.
        q, k, v = self.pad(query), self.pad(key), self.pad(value)
        keys = self.mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=keys)
        return attended.transpose(1, 2)[self.rows, self.positions]


def rotary_tables(entry: Entry, coords: Tensor) -> tuple[Tensor, Tensor]:
    """Use time for behavior, row and time for grids, and t, x, y, z for volumes."""
    if entry.key == "behavior/continuous":
        coords = coords[:, -1:]
    axes = coords.shape[-1]
    bases = entry.rope_base
    if len(bases) == 1:
        bases = bases * axes
    elif axes == 4 and len(bases) == 2:
        bases = (bases[0],) + (bases[1],) * 3
    if len(bases) != axes or HEAD_DIM % (2 * axes):
        raise ValueError(f"Incompatible rotary axes for {entry.key}")
    width = HEAD_DIM // (2 * axes)
    index = torch.arange(width, device=coords.device, dtype=torch.float32)
    angles = [
        coords[:, i : i + 1].float() * (base ** (-index / width))[None, :]
        for i, base in enumerate(bases)
    ]
    theta = torch.cat(angles, dim=-1)
    return theta.cos(), theta.sin()


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([left * c - right * s, left * s + right * c], dim=-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.q_norm = nn.LayerNorm(HEAD_DIM, eps=1e-6)
        self.k_norm = nn.LayerNorm(HEAD_DIM, eps=1e-6)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: Tensor, layout: Layout, cos: Tensor, sin: Tensor) -> Tensor:
        q, k, v = self.qkv(x).reshape(-1, 3, HEADS, HEAD_DIM).unbind(1)
        q = _rotate(self.q_norm(q), cos, sin)
        k = _rotate(self.k_norm(k), cos, sin)
        return self.proj(layout.attend(q, k, v).reshape(-1, WIDTH))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((WIDTH,), 1e-4))

    def forward(self, x: Tensor) -> Tensor:
        return self.gamma * x


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = Attention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = MLP()
        self.ls2 = LayerScale()

    def forward(self, x: Tensor, layout: Layout, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), layout, cos, sin))
        return x + self.ls2(self.mlp(self.norm2(x)))
