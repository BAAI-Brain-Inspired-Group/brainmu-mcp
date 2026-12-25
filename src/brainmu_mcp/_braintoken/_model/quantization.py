"""Attention projections and product quantization with eight independent codebooks."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import HEAD_DIM, HEADS, WIDTH, Layout

N_CODEBOOKS = 8
CODEBOOK_SIZE = 4096
CODE_DIM = 8
LATENT_DIM = N_CODEBOOKS * CODE_DIM


class ProjectionAttention(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.reduce_heads = in_dim > out_dim
        self.qkv = nn.Linear(in_dim, WIDTH * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(WIDTH))
        self.v_bias = nn.Parameter(torch.zeros(WIDTH))
        self.register_buffer("zero_k_bias", torch.zeros(WIDTH))
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: Tensor, layout: Layout) -> Tensor:
        bias = torch.cat([self.q_bias, self.zero_k_bias, self.v_bias])
        qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.reshape(-1, 3, HEADS, HEAD_DIM).unbind(1)
        attended = layout.attend(q, k, v)
        x = attended.mean(dim=1) if self.reduce_heads else attended.reshape(-1, WIDTH)
        return self.proj(x)


class GatedMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.w0 = nn.Linear(dim, 2 * dim)
        self.w1 = nn.Linear(dim, 2 * dim)
        self.w2 = nn.Linear(2 * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.w2(F.gelu(self.w0(x), approximate="tanh") * self.w1(x))


class Projection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.attn = ProjectionAttention(in_dim, out_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.mlp = GatedMLP(out_dim)

    def forward(self, x: Tensor, layout: Layout) -> Tensor:
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x), layout)
        return x + self.mlp(self.norm2(x))


class Codebook(nn.Module):
    def __init__(self):
        super().__init__()
        self.codebook = nn.Embedding(CODEBOOK_SIZE, CODE_DIM)

    @property
    def vectors(self) -> Tensor:
        return F.normalize(self.codebook.weight, dim=1)


class Quantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.codebooks = nn.ModuleList([Codebook() for _ in range(N_CODEBOOKS)])

    def encode(self, features: Tensor) -> Tensor:
        """Find the nearest unit vector in each 8-dimensional subspace."""
        indices = [
            (F.normalize(part, dim=-1) @ book.vectors.T).argmax(dim=1)
            for part, book in zip(features.split(CODE_DIM, dim=-1), self.codebooks, strict=True)
        ]
        return torch.stack(indices, dim=1)

    def decode(self, ids: Tensor) -> Tensor:
        return torch.cat(
            [
                F.embedding(ids[:, i].contiguous(), book.vectors)
                for i, book in enumerate(self.codebooks)
            ],
            dim=-1,
        )
