"""Modality-specific convolutional encoders and decoders.

A grid is indexed by sensor and time. A volume is indexed by time and
three spatial axes. Both are projected into the same 1024-dimensional space.
"""

from __future__ import annotations

from math import prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..registry import Entry
from .volumes import VolumeConv, VolumeLinear, VolumeNorm, VolumeNormAct, upsample_volume

Stride = tuple[int, ...]


class GridNorm(nn.LayerNorm):
    """Normalize over channels independently at each sensor and time step."""

    def __init__(self, channels: int, activate: bool = False):
        super().__init__(channels, eps=1e-6)
        self.activate = activate

    def forward(self, x: Tensor) -> Tensor:
        x = super().forward(x.movedim(1, -1)).movedim(-1, 1)
        return F.gelu(x) if self.activate else x


def _conv(in_dim: int, out_dim: int, stride: Stride, *, depthwise: bool = False) -> nn.Module:
    if len(stride) == 4:
        return VolumeConv(in_dim, out_dim, stride, depthwise=depthwise)
    groups = in_dim if depthwise else 1
    return nn.Conv2d(in_dim, out_dim, 3, stride=stride, padding=1, groups=groups)


def _pointwise(in_dim: int, out_dim: int, volume: bool) -> nn.Module:
    if volume:
        return VolumeLinear(in_dim, out_dim)
    return nn.Conv2d(in_dim, out_dim, 1)


class Downsample(nn.Module):
    """The shortcut uses learned downsampling or max pooling, depending on the input."""

    def __init__(self, in_dim: int, out_dim: int, stride: Stride, mode: str):
        super().__init__()
        self.mode = mode
        if mode == "conv":
            self.downsample = _conv(in_dim, out_dim, stride)
        elif mode == "max_pool" and len(stride) == 2:
            self.pool = nn.MaxPool2d(3, stride=stride, padding=1)
            self.expand = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        else:
            raise ValueError(f"Unsupported downsampling mode {mode!r}")

    def forward(self, x: Tensor) -> Tensor:
        if self.mode == "conv":
            return self.downsample(x)
        return self.expand(self.pool(x))


class Upsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: Stride):
        super().__init__()
        self.scale = scale
        self.conv = _conv(in_dim, out_dim, (1,) * len(scale))

    def forward(self, x: Tensor) -> Tensor:
        if len(self.scale) == 4:
            x = upsample_volume(x, self.scale)
        else:
            x = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return self.conv(x)


class ConvBlock(nn.Module):
    """Residual block with an expansion, depthwise convolution and projection."""

    def __init__(self, in_dim: int, out_dim: int, stride: Stride, mode: str, *, decode: bool):
        super().__init__()
        self.volume = len(stride) == 4
        self.decode = decode
        hidden = out_dim * 4
        rescale = max(stride) > 1
        if rescale:
            self.shortcut = (
                Upsample(in_dim, out_dim, stride)
                if decode
                else Downsample(in_dim, out_dim, stride, mode)
            )
        elif in_dim != out_dim:
            self.shortcut = _pointwise(in_dim, out_dim, self.volume)
        else:
            self.shortcut = nn.Identity()

        norm = VolumeNormAct if self.volume else GridNorm
        self.pre_norm = norm(in_dim, activate=False)
        self.conv1_1x1 = _pointwise(in_dim, hidden, self.volume)
        conv_stride = (1,) * len(stride) if decode else stride
        self.conv2_kxk = _conv(hidden, hidden, conv_stride, depthwise=True)
        self.conv3_1x1 = _pointwise(hidden, out_dim, self.volume)
        # Grid decoders upsample the expanded channels. Volume decoders first
        # project back to the output dimension to limit the size of each frame.
        width = out_dim if self.volume else hidden
        self.up = Upsample(width, width, stride) if rescale and decode else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        skip = self.shortcut(x)
        x = F.gelu(self.conv1_1x1(self.pre_norm(x)))
        if self.decode and not self.volume:
            x = self.up(x).contiguous()
        x = self.conv3_1x1(F.gelu(self.conv2_kxk(x)))
        if self.decode and self.volume:
            x = self.up(x)
        return x + skip


def _stage(
    in_dim: int, out_dim: int, depth: int, stride: Stride, entry: Entry, *, decode: bool = False
) -> nn.Sequential:
    return nn.Sequential(
        *(
            ConvBlock(
                in_dim if i == 0 else out_dim,
                out_dim,
                stride if i == 0 else (1,) * len(stride),
                entry.shortcut_downsample,
                decode=decode,
            )
            for i in range(depth)
        )
    )


def _strides(entry: Entry) -> tuple[Stride, ...]:
    strides = list(entry.encoder_stage_strides)
    while len(strides) < 3:
        strides.append((1,) * len(entry.canvas))
    patch = tuple(prod(steps) for steps in zip(entry.encoder_stem_stride, *strides, strict=True))
    if len(strides) != 3 or patch != entry.patch:
        raise ValueError(f"Encoder strides do not match the patch size of {entry.key}")
    return tuple(strides)


class Stem(nn.Module):
    def __init__(self, entry: Entry):
        super().__init__()
        norm = VolumeNormAct if entry.layout == "volume_4d" else GridNorm
        self.conv1 = _conv(entry.in_channels, 160, entry.encoder_stem_stride)
        self.norm1 = norm(160, activate=True)
        self.conv2 = _conv(160, 160, (1,) * len(entry.canvas))

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.norm1(self.conv1(x)))


class PatchProjection(nn.Module):
    def __init__(self, stride: Stride):
        super().__init__()
        self.norm = VolumeNorm(320) if len(stride) == 4 else GridNorm(320)
        self.proj = _conv(320, 1024, stride)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.norm(x))


class Backbone(nn.Module):
    def __init__(self, entry: Entry):
        super().__init__()
        first, second, last = _strides(entry)
        self.stem = Stem(entry)
        self.stages = nn.ModuleList(
            [
                _stage(160, 160, 2, first, entry),
                _stage(160, 320, 4, second, entry),
            ]
        )
        self.pool = PatchProjection(last)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.pool(x)


class Encoder(nn.Module):
    def __init__(self, entry: Entry):
        super().__init__()
        self.backbone = Backbone(entry)

    def forward(self, x: Tensor) -> Tensor:
        return self.backbone(x).flatten(2).transpose(1, 2)


class OutputHead(nn.Module):
    def __init__(self, entry: Entry, stride: Stride):
        super().__init__()
        volume = entry.layout == "volume_4d"
        norm = VolumeNormAct if volume else GridNorm
        middle = 160 if volume else 80
        unit = (1,) * len(stride)
        self.conv1 = Upsample(160, 160, stride)
        self.norm1 = norm(160, activate=True)
        self.conv2 = _conv(160, middle, unit)
        self.norm2 = norm(middle, activate=True)
        self.conv3 = _conv(middle, entry.in_channels, unit)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm1(self.conv1(x))
        return self.conv3(self.norm2(self.conv2(x)))


class Decoder(nn.Module):
    def __init__(self, entry: Entry):
        super().__init__()
        first, second, last = _strides(entry)
        self.up_conv1 = Upsample(1024, 320, entry.encoder_stem_stride)
        self.up_conv2 = _stage(320, 320, 4, first, entry, decode=True)
        self.up_conv3 = _stage(320, 160, 2, second, entry, decode=True)
        self.up_conv4 = OutputHead(entry, last)

    def _finish(self, x: Tensor) -> Tensor:
        return self.up_conv4(self.up_conv3(x))

    def forward(self, x: Tensor, *, tiled: bool = False) -> Tensor:
        x = self.up_conv2(self.up_conv1(x))
        if not tiled:
            return self._finish(x)

        # The last two stages have at most six radius-one convolutions
        # along any spatial axis. Overlap the intermediate representation
        # by that radius and keep only the center of each decoded slab.
        volume = x.ndim == 6
        axis = max(range(3 if volume else 2, x.ndim), key=lambda i: x.shape[i])
        length = x.shape[axis]
        step = 8 if volume else 128
        if length <= step:
            return self._finish(x)
        slabs = []
        halo = 6
        for start in range(0, length, step):
            stop = min(length, start + step)
            left, right = max(0, start - halo), min(length, stop + halo)
            slab = self._finish(x.narrow(axis, left, right - left).contiguous())
            scale = slab.shape[axis] // (right - left)
            slabs.append(slab.narrow(axis, (start - left) * scale, (stop - start) * scale))
        return torch.cat(slabs, dim=axis)
