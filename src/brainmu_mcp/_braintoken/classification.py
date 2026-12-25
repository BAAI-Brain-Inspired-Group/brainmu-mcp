"""A trainable classification head for fixed-length time series.

Prepare each window independently with the frozen tokenizer. Keep the same
input type, row order and window length throughout a task. The head starts
with new weights for each task and consumes batches of window features.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._model.attention import WIDTH
from .api import Encoded
from .preprocess import Prepared
from .registry import get_entry
from .side import side_info


def window_features(
    window: Prepared, tokens: Encoded, hidden: Tensor, *, coords=None
) -> dict[str, Tensor]:
    """Pack frozen decoder features and patch metadata for one window on CPU.

    Use the output of tokenizer.decoder_features(tokens) in token order.
    Optional coords map row names to (x, y, z) in millimeters. Every patch
    must contain at least one observation. Edge patches may be partial.
    """
    entry = get_entry(window.entry)
    if entry.layout == "volume_4d" or window.entry != tokens.entry:
        raise ValueError("Use a time-series window and its corresponding tokens")
    if window.row_offset or len(window.rows) != window.total_rows:
        raise ValueError("Each window must fit in one row block")
    if hidden.shape != (tokens.n_tokens, WIDTH):
        raise ValueError(f"Expected one {WIDTH}-dimensional vector per token")
    height, step = entry.patch
    blocks = math.ceil(len(window.rows) / height)
    frames = math.ceil(window.n_time / step)
    indices = tokens.coordinates.cpu()
    expected = torch.arange(blocks * frames)
    if not torch.equal(indices, torch.stack((expected // frames, expected % frames), dim=1)):
        raise ValueError("The classification head requires a complete grid of patches")

    info = side_info(window, coords=coords)
    rows = blocks * height
    stats = info.row_features[:, :rows].transpose(1, 0, 2)
    midpoints = (info.cell_start_s + info.cell_end_s) / 2
    return {
        "patches": hidden.detach()
        .to(device="cpu", dtype=torch.float32)
        .reshape(blocks, frames, WIDTH),
        "stats": torch.from_numpy(stats.copy()).reshape(blocks, height, entry.in_channels, 4),
        "scale": torch.from_numpy(info.group_log_scale),
        "xyz": torch.from_numpy(info.coords[:rows].copy()).reshape(blocks, height, 3),
        "known": torch.from_numpy(info.coords_known[:rows].copy()).reshape(blocks, height),
        "time": torch.from_numpy(midpoints.astype(np.float32)),
    }


def _zero_linear(inputs: int, outputs: int) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _Position(nn.Module):
    """Add spatial and temporal information through zero-initialized projections."""

    def __init__(self, width: int):
        super().__init__()
        self.xyz_fc1 = nn.Linear(36, 32)
        self.xyz_unknown = nn.Parameter(torch.zeros(32))
        self.xyz_fc2 = _zero_linear(32, width)
        self.time = nn.Sequential(nn.Linear(32, 32), nn.GELU(), _zero_linear(32, width))

    def forward(self, xyz: Tensor, known: Tensor, time: Tensor) -> Tensor:
        frequencies = 10.0 ** -torch.arange(6, device=xyz.device, dtype=torch.float32)
        angles = (xyz / 10).unsqueeze(-1) * frequencies
        spatial = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        spatial = F.gelu(self.xyz_fc1(spatial))
        spatial = torch.where(known.unsqueeze(-1), spatial, self.xyz_unknown)
        location = self.xyz_fc2(spatial.mean(dim=2))

        periods = torch.logspace(-2, 3, 16, device=time.device)
        phase = 2 * math.pi * time.unsqueeze(-1) / periods
        temporal = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))
        return location[:, :, None] + temporal[:, None, :]


class ClassificationHead(nn.Module):
    """Classify windows with a bidirectional GRU over time-ordered frames.

    Pass a batch of dictionaries from window_features, collated by a PyTorch
    DataLoader. Each row has a fixed position in every frame. Inputs such as
    cells and units without stable identities can use shared_rows=False.
    Binary tasks return one logit per window. Multiclass tasks return one
    logit per class. Use eval() to disable training-time augmentation.
    """

    row_width = 16

    def __init__(self, input_type: str, n_rows: int, n_classes: int, *, shared_rows: bool = True):
        super().__init__()
        entry = get_entry(input_type)
        if entry.layout == "volume_4d" or not 1 <= n_rows <= entry.canvas[0]:
            raise ValueError("Choose a time-series input and a row count within its capacity")
        if n_classes < 2:
            raise ValueError("Classification requires at least two classes")
        self.height = entry.patch[0]
        self.blocks = math.ceil(n_rows / self.height)
        self.components = entry.in_channels
        rows = self.blocks * self.height
        ids = torch.arange(1, rows + 1)
        ids[ids > (n_rows if shared_rows else 0)] = 0
        self.register_buffer("row_ids", ids.view(self.blocks, self.height), persistent=False)
        width = self.height * self.row_width
        self.norm = nn.LayerNorm(WIDTH)
        self.proj = nn.Linear(WIDTH, width)
        self.side = _Position(width)
        self.ident = nn.Embedding(n_rows + 1 if shared_rows else 1, 32, padding_idx=0)
        nn.init.normal_(self.ident.weight[1:], std=0.02)
        self.id_film = nn.Linear(32, 2 * self.row_width, bias=False)
        nn.init.zeros_(self.id_film.weight)
        frame_size = rows * (self.row_width + self.components * 4)
        self.frame = nn.Sequential(nn.Dropout(0.2), nn.Linear(frame_size, 128), nn.GELU())
        self.gwin = _zero_linear(self.components, 128)
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(256, 1 if n_classes == 2 else n_classes)

    def _rows(self, batch: dict[str, Tensor]) -> Tensor:
        x = batch["patches"]
        size, blocks, frames, _ = x.shape
        h = self.proj(self.norm(x)) + self.side(batch["xyz"], batch["known"], batch["time"])
        h = F.gelu(h).reshape(size, blocks, frames, self.height, self.row_width)
        ids = self.row_ids[None, :, None].expand(size, blocks, frames, self.height)
        stats = batch["stats"].unsqueeze(2).expand(-1, -1, frames, -1, -1, -1)
        if self.training:
            ids = ids.masked_fill(torch.rand(ids.shape, device=x.device) < 0.1, 0)
            noise = torch.randn_like(stats) * 0.05
            noise[..., 2] = 0
            stats = stats + noise * stats[..., 2:3]
        scale, shift = self.id_film(self.ident(ids)).chunk(2, dim=-1)
        return torch.cat([h * (1 + scale) + shift, stats.flatten(-2)], dim=-1)

    def _augment(self, rows: Tensor, present: Tensor) -> tuple[Tensor, Tensor]:
        """Drop patches and rows, then shift by up to one frame without wrapping."""
        size, blocks, frames, height, _ = rows.shape
        device = rows.device
        patches = torch.rand(size, blocks, frames, device=device) >= 0.2
        patches[:, 0, 0] |= ~patches.flatten(1).any(1)
        remove = (torch.rand(size, blocks, height, device=device) < 0.2) & present
        remove &= present.sum((1, 2), keepdim=True) >= 4
        remove &= (present & ~remove).any((1, 2), keepdim=True)
        keep = patches.unsqueeze(-1) & ~remove.unsqueeze(2)
        shift = torch.randint(-1, 2, (size, 1), device=device)
        time = torch.arange(frames, device=device)[None, :] - shift
        valid = (time >= 0) & (time < frames)
        index = time.clamp(0, frames - 1)
        active = keep.any(dim=(1, 3))
        shifted = active.gather(1, index) & valid
        fallback = ~shifted.any(1, keepdim=True)
        source = torch.where(fallback, torch.arange(frames, device=device), index)
        active = torch.where(fallback, active, shifted)
        rows = rows * keep.unsqueeze(-1)
        rows = rows.gather(2, source[:, None, :, None, None].expand_as(rows))
        return rows * active[:, None, :, None, None], active

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Return unnormalized scores of shape [batch] or [batch, classes]."""
        x = batch["patches"]
        if x.ndim != 4 or x.shape[1] != self.blocks or x.shape[-1] != WIDTH:
            raise ValueError("Expected patches shaped [batch, row blocks, frames, 1024]")
        if batch["stats"].shape != (x.shape[0], self.blocks, self.height, self.components, 4):
            raise ValueError("Row statistics do not match this head's input type")
        rows = self._rows(batch)
        if self.training:
            rows, active = self._augment(rows, batch["stats"][..., 2].bool().any(-1))
        frames = self.frame(rows.transpose(1, 2).flatten(2))
        states, _ = self.gru(frames + self.gwin(batch["scale"])[:, None])
        states = self.drop(states)
        if self.training:
            pooled = (states * active.unsqueeze(-1)).sum(1) / active.sum(1, keepdim=True)
        else:
            pooled = states.mean(1)
        return self.out(pooled).squeeze(-1)
