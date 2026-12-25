"""Spatial and temporal operations on [batch, channels, time, x, y, z] tensors."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class VolumeNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


class VolumeNormAct(nn.Module):
    def __init__(self, channels: int, activate: bool):
        super().__init__()
        self.norm = VolumeNorm(channels)
        self.act = nn.GELU() if activate else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(x))


class VolumeLinear(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x.movedim(1, -1)).movedim(-1, 1).contiguous()


class VolumeConv(nn.Module):
    """Apply a spatial convolution to each frame, then mix the short time axis.

    The model uses at most two frames. Expressing the temporal convolution as
    a matrix avoids materializing a separate sequence for every voxel.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, ...] = (1, 1, 1, 1),
        *,
        depthwise: bool = False,
    ):
        super().__init__()
        self.depthwise = depthwise
        groups = in_channels if depthwise else 1
        self.spatial = nn.Conv3d(
            in_channels, out_channels, 3, stride=stride[1:], padding=1, groups=groups
        )
        self.temporal = nn.Conv1d(
            out_channels, out_channels, 3, stride=stride[0], padding=1, groups=groups
        )

    def _mixing_matrix(self, frames: int) -> Tensor:
        weight = self.temporal.weight
        stride = self.temporal.stride[0]
        channels, width, kernel = weight.shape
        outputs = (frames - 1) // stride + 1
        mixing = weight.new_zeros(channels, outputs, width, frames)
        for dst in range(outputs):
            for src in range(frames):
                offset = src - dst * stride + kernel // 2
                if 0 <= offset < kernel:
                    mixing[:, dst, :, src] = weight[:, :, offset]
        return mixing

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, *space = x.shape
        frames = x.transpose(1, 2).reshape(b * t, c, *space)
        spatial = self.spatial(frames)
        x = spatial.reshape(b, t, *spatial.shape[1:])
        if t == 1 and self.temporal.stride[0] == 1:
            return x.transpose(1, 2)

        matrix = self._mixing_matrix(t)
        if self.depthwise:
            result = torch.einsum("btcxyz,cot->bcoxyz", x, matrix[:, :, 0, :])
        else:
            result = torch.einsum("btcxyz,doct->bdoxyz", x, matrix)
        return result.add_(self.temporal.bias[None, :, None, None, None, None])


def upsample_volume(x: Tensor, scale: tuple[int, ...]) -> Tensor:
    """Nearest-neighbor interpolation in time, then in space."""
    b, c, t, nx, ny, nz = x.shape
    if scale[0] > 1:
        x = x.permute(0, 3, 4, 5, 1, 2).reshape(b * nx * ny * nz, c, t)
        x = F.interpolate(x, scale_factor=scale[0], mode="nearest")
        t = x.shape[-1]
        x = x.reshape(b, nx, ny, nz, c, t).permute(0, 4, 5, 1, 2, 3)
    if max(scale[1:]) > 1:
        x = x.contiguous().transpose(1, 2).reshape(b * t, c, nx, ny, nz)
        x = F.interpolate(x, scale_factor=scale[1:], mode="nearest")
        x = x.reshape(b, t, c, *x.shape[-3:]).transpose(1, 2)
    return x


class DetailRefiner(nn.Module):
    """Refine each reconstructed volume with a spatial residual."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(channels, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(16, 16, 3, padding=1, groups=16),
            nn.GELU(),
            nn.Conv3d(16, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, *space = x.shape
        frames = x.transpose(1, 2).reshape(b * t, c, *space)
        y = frames + 0.2 * self.net(frames)
        return y.reshape(b, t, c, *space).transpose(1, 2)
