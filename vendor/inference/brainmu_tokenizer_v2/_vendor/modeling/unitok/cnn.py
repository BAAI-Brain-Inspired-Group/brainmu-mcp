"""ViTamin convolutional primitives adapted from the verified Monkey v3 implementation.

Registry entries choose every stride, input slot and output head. Source hashes
are recorded in reference_sources.json; no import from historical repositories.
"""
import math
from dataclasses import dataclass
from functools import partial
from typing import Optional, Tuple, Union
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.layers import DropPath, create_conv2d, get_norm_act_layer, get_norm_layer, make_divisible, to_2tuple
from timm.layers.norm_act import _create_act
from timm.models._manipulate import checkpoint_seq, named_apply
from .padding import apply_spatial, mask_spatial

_CONV3D_SAFE_BATCH = 2
_T_FOLD_THRESHOLD = 4


@dataclass
class VitConvCfg:
    expand_ratio: float = 4.0
    expand_output: bool = True  # calculate expansion channels from output (vs input chs)
    kernel_size: int = 3
    group_size: int = 1  # 1 == depthwise
    pre_norm_act: bool = False  # activation after pre-norm
    stride_mode: str = 'dw'  # stride done via one of 'pool', '1x1', 'dw'
    pool_type: str = 'avg2'
    downsample_pool_type: str = 'avg2'
    act_layer: str = 'gelu' # stem & stage 1234
    act_layer1: str = 'gelu' # stage 1234
    act_layer2: str = 'gelu' # stage 1234
    norm_layer: str = ''
    norm_layer_cl: str = ''
    norm_eps: Optional[float] = None
    down_shortcut: Optional[bool] = True
    mlp: str = 'mlp'

    def __post_init__(self):
        # mbconv vs convnext blocks have different defaults, set in post_init to avoid explicit config args
        use_mbconv = True
        if not self.norm_layer:
            self.norm_layer = 'batchnorm2d' if use_mbconv else 'layernorm2d'
        if not self.norm_layer_cl and not use_mbconv:
            self.norm_layer_cl = 'layernorm'
        if self.norm_eps is None:
            self.norm_eps = 1e-5 if use_mbconv else 1e-6
        self.downsample_pool_type = self.downsample_pool_type or self.pool_type


@dataclass
class VitCfg:
    # embed_dim: Tuple[int, ...] = (96, 192, 384, 768)
    embed_dim: Tuple[Union[int, Tuple[int, ...]], ...] = (96, 192, 384, 768)
    depths: Tuple[Union[int, Tuple[int, ...]], ...] = (2, 3, 5, 2)
    stem_width: int = 64
    conv_cfg: VitConvCfg = None
    weight_init: str = 'vit_eff'
    head_type: str = ""
    stem_type: str = "stem"
    ln2d_permute: bool = True
    strides: Tuple[Union[int, Tuple[int, int]], ...] = ((2, 2), (2, 2), (2, 2))
    stem_stride: Union[int, Tuple[int, int]] = (2, 2)


def _init_conv(module, name, scheme=''):
    if isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out //= module.groups
        nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _create_conv2d_fixed_pad(
    in_chs: int,
    out_chs: int,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    dilation: Union[int, Tuple[int, int]] = 1,
    groups: int = 1,
    bias: bool = True,
):
    """Use symmetric 3x3-style padding so token grids follow floor division."""
    kernel_size = to_2tuple(kernel_size)
    stride = to_2tuple(stride)
    dilation = to_2tuple(dilation)
    padding = tuple(((k - 1) * d) // 2 for k, d in zip(kernel_size, dilation))
    return nn.Conv2d(
        in_chs,
        out_chs,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
    )


def _normalize_shortcut_downsample_mode(
    mode: Optional[str],
    field_name: str = "shortcut_downsample",
) -> str:
    if mode is None:
        raise ValueError(f"{field_name} cannot be None")
    normalized = str(mode).strip().lower().replace("-", "_")
    alias_map = {
        "avg": "avg_pool",
        "avgpool": "avg_pool",
        "avg_pool": "avg_pool",
        "max": "max_pool",
        "maxpool": "max_pool",
        "max_pool": "max_pool",
        "conv": "conv",
        "strided_conv": "conv",
    }
    if normalized not in alias_map:
        valid = "', '".join(sorted(set(alias_map.values())))
        raise ValueError(f"{field_name} must be one of '{valid}', got {mode!r}")
    return alias_map[normalized]


class Stem(nn.Module):
    def __init__(
            self,
            in_chs: int,
            out_chs: int,
            act_layer: str = 'gelu',
            norm_layer: str = 'layernorm2d',
            norm_eps: float = 1e-6,
            bias: bool = True,
            stride: Union[int, Tuple[int, int]] = 2,
    ):
        super().__init__()
        self.grad_checkpointing=False
        norm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)
        self.out_chs = out_chs
        # timm.create_conv2d uses same-ish padding for stride > 1, which can add
        # extra EEG/MEG tokens (for example 640 -> 161 with stride 4). Keep the
        # frontend on standard symmetric padding so shapes match data-side
        # floor-division token counting.
        self.conv1 = _create_conv2d_fixed_pad(in_chs, out_chs, 3, stride=stride, bias=bias)
        self.norm1 = norm_act_layer(out_chs)
        self.conv2 = _create_conv2d_fixed_pad(out_chs, out_chs, 3, stride=1, bias=bias)
        named_apply(_init_conv, self)

    def forward(self, x):
        if self.grad_checkpointing:
            x = checkpoint(self.conv1, x, use_reentrant=False)
            x = self.norm1(x)
            x = checkpoint(self.conv2, x, use_reentrant=False)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.conv2(x)

        return x


class Downsample2d(nn.Module):
    def __init__(
            self,
            dim: int,
            dim_out: int,
            mode: str = 'avg_pool',
            pool_type: Optional[str] = None,
            bias: bool = True,
            stride: Union[int, Tuple[int, int]] = 2,
    ):
        super().__init__()
        if pool_type is not None:
            mode = pool_type
        self.mode = _normalize_shortcut_downsample_mode(mode, "mode")
        if self.mode == 'avg_pool':
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1, count_include_pad=False)
        elif self.mode == 'max_pool':
            self.pool = nn.MaxPool2d(kernel_size=3, stride=stride, padding=1)
        else:
            self.downsample = nn.Conv2d(dim, dim_out, kernel_size=3, stride=stride, padding=1, bias=bias)
            return

        if dim != dim_out:
            self.expand = nn.Conv2d(dim, dim_out, 1, bias=bias) # 1x1 conv
        else:
            self.expand = nn.Identity()

    def forward(self, x):
        if self.mode == 'conv':
            return self.downsample(x)
        x = self.pool(x)  # spatial downsample
        x = self.expand(x)  # expand chs
        return x


class StridedConv(nn.Module):
    """ downsample 2d as well
    """
    def __init__(
            self,
            kernel_size=3,
            stride: Union[int, Tuple[int, int]] = 2,
            padding=1,
            in_chans=3,
            embed_dim=768,
            ln2d_permute=True
    ):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.permute = ln2d_permute # TODO: disable
        norm_layer = partial(get_norm_layer('layernorm2d'), eps=1e-6)
        self.norm = norm_layer(in_chans) # affine over C

    def forward(self, x):
        x = self.norm(x)
        x = self.proj(x)
        return x


class MbConvLNBlock(nn.Module):
    """ Pre-Norm Conv Block - 1x1 - kxk - 1x1, w/ inverted bottleneck (expand)
    """
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        stride: Union[int, Tuple[int, int]] = 1,
        drop_path: float = 0.,
        kernel_size: int = 3,
        norm_layer: str = 'layernorm2d',
        norm_eps: float = 1e-6,
        act_layer: str = 'gelu',
        expand_ratio: float = 4.0,
        grad_checkpointing: bool = False,
        shortcut_downsample: str = 'avg_pool',
        pool: Optional[str] = None,
    ):
        super(MbConvLNBlock, self).__init__()
        self.grad_checkpointing = grad_checkpointing
        self.stride, self.in_chs, self.out_chs = stride, in_chs, out_chs
        if pool is not None:
            shortcut_downsample = pool
        self.shortcut_downsample = _normalize_shortcut_downsample_mode(
            shortcut_downsample, "shortcut_downsample"
        )
        mid_chs = make_divisible(out_chs * expand_ratio)
        prenorm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)

        stride_t = to_2tuple(stride)
        if stride_t[0] > 1 or stride_t[1] > 1:
            self.shortcut = Downsample2d(
                in_chs,
                out_chs,
                mode=self.shortcut_downsample,
                bias=True,
                stride=stride,
            )
        elif in_chs != out_chs:
            self.shortcut = nn.Conv2d(in_chs, out_chs, 1, bias=True)
        else:
            self.shortcut = nn.Identity()

        self.pre_norm = prenorm_act_layer(in_chs, apply_act=False)
        self.down = nn.Identity()
        self.conv1_1x1 = create_conv2d(in_chs, mid_chs, 1, stride=1, bias=True)
        self.act1 = _create_act(act_layer, inplace=True)
        self.act2 = _create_act(act_layer, inplace=True)

        self.conv2_kxk = _create_conv2d_fixed_pad(
            mid_chs, mid_chs, kernel_size, stride=stride, dilation=1, groups=mid_chs, bias=True
        )
        self.conv3_1x1 = create_conv2d(mid_chs, out_chs, 1, bias=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def init_weights(self, scheme=''):
        named_apply(partial(_init_conv, scheme=scheme), self)

    def _forward_impl(self, x):
        """Forward pass suitable for activation checkpointing."""
        x = self.pre_norm(x)
        x = self.down(x)  # nn.Identity()

        x = self.conv1_1x1(x)
        x = self.act1(x)

        x = self.conv2_kxk(x)
        x = self.act2(x)

        x = self.conv3_1x1(x)
        return x

    def forward(self, x):
        shortcut = self.shortcut(x)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)

        x = self.drop_path(x) + shortcut
        return x


class MbConvStages(nn.Module):
    """ MobileConv for stage 1 and stage 2 of ViTamin
    """
    def __init__(
            self,
        cfg: VitCfg,
        img_size: Union[int, Tuple[int, int]] = 224, # place holder
        in_chans: int = 1,
        dual_stem: bool = False,
        grad_checkpointing: bool = False,
        shortcut_downsample: str = 'avg_pool',
        pool: Optional[str] = None,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.dual_stem = dual_stem
        if pool is not None:
            shortcut_downsample = pool
        self.shortcut_downsample = _normalize_shortcut_downsample_mode(
            shortcut_downsample, "shortcut_downsample"
        )
        if dual_stem:
            self.stem1 = Stem(
                in_chs=in_chans,
                out_chs=cfg.stem_width,
                stride=cfg.stem_stride,
            )
            self.stem2 = Stem(
                in_chs=in_chans,
                out_chs=cfg.stem_width,
                stride=cfg.stem_stride,
            )
        else:
            self.stem = Stem(
                in_chs=in_chans,
                out_chs=cfg.stem_width,
                stride=cfg.stem_stride,
            )
        stages = []
        self.num_stages = len(cfg.embed_dim)
        for s, dim in enumerate(cfg.embed_dim[:2]): # stage
            blocks = []
            stage_in_chs = cfg.embed_dim[s-1] if s>0 else cfg.stem_width
            for d in range(cfg.depths[s]):
                blocks += [MbConvLNBlock(
                        in_chs = stage_in_chs if d==0 else dim,
                        out_chs = dim,
                        stride = cfg.strides[s] if d == 0 else 1,
                        grad_checkpointing = grad_checkpointing,
                        shortcut_downsample=self.shortcut_downsample,
                    )]
            blocks = nn.Sequential(*blocks)
            stages += [blocks]

        self.stages = nn.ModuleList(stages)
        self.pool = StridedConv(
                        stride=cfg.strides[2] if len(cfg.strides) > 2 else 2,
                        in_chans=cfg.embed_dim[1],
                        embed_dim=cfg.embed_dim[2]
                    )

    def set_grad_checkpointing(self, enable: bool = True):
        """Set gradient checkpointing recursively on all submodules."""
        self.grad_checkpointing = enable
        # Configure checkpointing for the stem.
        if self.dual_stem:
            self.stem1.grad_checkpointing = enable
            self.stem2.grad_checkpointing = enable
        else:
            self.stem.grad_checkpointing = enable
        # Configure checkpointing for all MbConvLNBlock instances.
        for stage in self.stages:
            for block in stage:
                if hasattr(block, 'grad_checkpointing'):
                    block.grad_checkpointing = enable

    def forward(self, x):
        if self.dual_stem:
            x1, x2 = x
            # Either input may be None.
            if x1 is not None and x2 is not None:
                x1 = self.stem1(x1)
                x2 = self.stem2(x2)
                x = torch.cat([x1, x2], dim=0)
            elif x1 is not None:
                x = self.stem1(x1)
            elif x2 is not None:
                x = self.stem2(x2)
            else:
                raise ValueError("At least one of x1 or x2 must be provided when dual_stem=True")
        else:
            x = self.stem(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for stage in self.stages:
                x = checkpoint_seq(stage, x)
            x = checkpoint(self.pool, x, use_reentrant=False)
        else:
            for stage in self.stages:
                x = stage(x)
            x = self.pool(x)

        return x


class GeGluMlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        act_layer = None,
        drop = 0.0,
        grad_checkpointing: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        norm_layer = partial(get_norm_layer('layernorm'), eps=1e-6)
        self.norm = norm_layer(in_features)
        self.act = nn.GELU(approximate='tanh')
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def _forward_impl(self, x):
        """Forward pass including large matrix operations, suitable for activation checkpointing."""
        x = self.norm(x)
        x = self.act(self.w0(x)) * self.w1(x)
        x = self.w2(x)
        return x

    def forward(self, x):
        if self.grad_checkpointing and not torch.jit.is_scripting():
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class Upsample2d(nn.Module):
    def __init__(self, dim, dim_out, scale_factor=2):
        super().__init__()
        self.scale_factor = to_2tuple(scale_factor)
        self.conv = torch.nn.Conv2d(dim, dim_out, kernel_size=3, stride=1, padding=1)

    def forward_masked(self, x, mask):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest').contiguous()
        return apply_spatial(self.conv, x, mask)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')
        x = self.conv(x)
        return x


def to_4tuple(x):
    if isinstance(x, (tuple, list)):
        if len(x) != 4:
            raise ValueError(f"Expected a 4-tuple, got {x}")
        return tuple(int(v) for v in x)
    v = int(x)
    return (v, v, v, v)


def _build_temporal_matrix_dw(conv1d: nn.Conv1d, T_in: int) -> torch.Tensor:
    """Build effective (C, T_out, T_in) matrix for a depthwise Conv1d on short input.

    Avoids the massive (B*X*Y*Z, C, T) reshape by precomputing the
    equivalent per-channel mixing matrix for the given input length.
    """
    weight = conv1d.weight                          # (C, 1, K)
    K = weight.shape[2]
    pad = K // 2
    stride = conv1d.stride[0]
    T_out = (T_in + 2 * pad - K) // stride + 1
    eff = weight.new_zeros(weight.shape[0], T_out, T_in)
    for to_ in range(T_out):
        for ti in range(T_in):
            k = ti - to_ * stride + pad
            if 0 <= k < K:
                eff[:, to_, ti] = weight[:, 0, k]
    return eff


def _build_temporal_matrix_full(conv1d: nn.Conv1d, T_in: int) -> torch.Tensor:
    """Build effective (C_out*T_out, C_in*T_in) weight for a non-depthwise Conv1d.

    The result can be used as a pointwise linear layer (fold T into channels)
    to avoid the (B*X*Y*Z, C, T) reshape.
    """
    weight = conv1d.weight                          # (C_out, C_in, K)
    C_out, C_in, K = weight.shape
    pad = K // 2
    stride = conv1d.stride[0]
    T_out = (T_in + 2 * pad - K) // stride + 1
    # (C_out, T_out, C_in, T_in)
    eff = weight.new_zeros(C_out, T_out, C_in, T_in)
    for to_ in range(T_out):
        for ti in range(T_in):
            k = ti - to_ * stride + pad
            if 0 <= k < K:
                eff[:, to_, :, ti] = weight[:, :, k]
    # Reshape to (C_out*T_out, C_in*T_in) for use as a linear weight
    return eff.reshape(C_out * T_out, C_in * T_in)


def _split_conv3d(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """Run Conv3d in chunks to avoid cuDNN wgrad kernel degradation.

    Smaller batches avoid slow weight-gradient kernels on some GPUs.
    """
    if x.shape[0] <= _CONV3D_SAFE_BATCH:
        return conv(x)
    chunks = x.split(_CONV3D_SAFE_BATCH, dim=0)
    return torch.cat([conv(c) for c in chunks], dim=0)


class LayerNorm4d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 4, 5, 1)
        x = self.norm(x)
        return x.permute(0, 5, 1, 2, 3, 4)


class LayerNormAct4d(nn.Module):
    def __init__(
        self,
        num_channels: int,
        act_layer: str = 'gelu',
        norm_eps: float = 1e-6,
        apply_act: bool = True,
    ):
        super().__init__()
        self.norm = LayerNorm4d(num_channels, eps=norm_eps)
        self.act = _create_act(act_layer, inplace=True) if apply_act else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        x = self.act(x)
        return x


class PointwiseConv4d(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(in_chs, out_chs, bias=bias)

    def forward(self, x):
        x = x.permute(0, 2, 3, 4, 5, 1)
        x = self.proj(x)
        return x.permute(0, 5, 1, 2, 3, 4).contiguous()


class PseudoConv4d(nn.Module):
    """Factorized 4D convolution: spatial Conv3d first, then temporal Conv1d.

    Spatial-first order lets the spatial stride shrink the volume before the
    temporal reshape, dramatically reducing the batch dimension of the Conv1d
    (e.g. 48³ instead of 96³) and cutting intermediate tensor sizes.
    """
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        kernel_size=3,
        stride: Union[int, Tuple[int, int, int, int]] = 1,
        bias: bool = True,
    ):
        super().__init__()
        kt, kx, ky, kz = to_4tuple(kernel_size)
        st, sx, sy, sz = to_4tuple(stride)
        self.spatial = nn.Conv3d(
            in_chs,
            out_chs,
            kernel_size=(kx, ky, kz),
            stride=(sx, sy, sz),
            padding=(kx // 2, ky // 2, kz // 2),
            bias=bias,
        )
        self.temporal = nn.Conv1d(
            out_chs, out_chs, kernel_size=kt, stride=st, padding=kt // 2, bias=bias
        )

    def forward(self, x):
        B, C, T, X, Y, Z = x.shape
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * T, C, X, Y, Z)
        x = _split_conv3d(self.spatial, x)
        out_chs = x.shape[1]
        xyz_shape = x.shape[-3:]
        x = x.reshape(B, T, out_chs, *xyz_shape)
        if T == 1 and self.temporal.stride[0] == 1:
            return x.permute(0, 2, 1, 3, 4, 5)
        if T <= _T_FOLD_THRESHOLD:
            eff = _build_temporal_matrix_full(self.temporal, T)
            C_out = self.temporal.weight.shape[0]
            T_out = eff.shape[0] // C_out
            eff_4d = eff.view(C_out, T_out, out_chs, T)
            x = torch.einsum('btcxyz,doct->bdoxyz', x, eff_4d)
            if self.temporal.bias is not None:
                x.add_(self.temporal.bias[None, :, None, None, None, None])
            return x
        x = x.permute(0, 2, 1, 3, 4, 5).contiguous()
        X2, Y2, Z2 = xyz_shape
        x = x.permute(0, 3, 4, 5, 1, 2).reshape(B * X2 * Y2 * Z2, out_chs, T)
        x = self.temporal(x)
        t_out = x.shape[-1]
        x = x.reshape(B, X2, Y2, Z2, out_chs, t_out).permute(0, 4, 5, 1, 2, 3)
        return x


class DepthwiseConv4d(nn.Module):
    """Factorized depthwise 4D convolution: spatial Conv3d first, then temporal Conv1d."""
    def __init__(
        self,
        channels: int,
        kernel_size=3,
        stride: Union[int, Tuple[int, int, int, int]] = 1,
        bias: bool = True,
    ):
        super().__init__()
        kt, kx, ky, kz = to_4tuple(kernel_size)
        st, sx, sy, sz = to_4tuple(stride)
        self.spatial = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kx, ky, kz),
            stride=(sx, sy, sz),
            padding=(kx // 2, ky // 2, kz // 2),
            groups=channels,
            bias=bias,
        )
        self.temporal = nn.Conv1d(
            channels,
            channels,
            kernel_size=kt,
            stride=st,
            padding=kt // 2,
            groups=channels,
            bias=bias,
        )

    def forward(self, x):
        B, C, T, X, Y, Z = x.shape
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * T, C, X, Y, Z)
        x = _split_conv3d(self.spatial, x)
        xyz_shape = x.shape[-3:]
        x = x.reshape(B, T, C, *xyz_shape)
        if T == 1 and self.temporal.stride[0] == 1:
            return x.permute(0, 2, 1, 3, 4, 5)
        if T <= _T_FOLD_THRESHOLD:
            eff = _build_temporal_matrix_dw(self.temporal, T)
            x = torch.einsum('btcxyz,cot->bcoxyz', x, eff)
            if self.temporal.bias is not None:
                x.add_(self.temporal.bias[None, :, None, None, None, None])
            return x
        x = x.permute(0, 2, 1, 3, 4, 5).contiguous()
        X2, Y2, Z2 = xyz_shape
        x = x.permute(0, 3, 4, 5, 1, 2).reshape(B * X2 * Y2 * Z2, C, T)
        x = self.temporal(x)
        t_out = x.shape[-1]
        x = x.reshape(B, X2, Y2, Z2, C, t_out).permute(0, 4, 5, 1, 2, 3)
        return x


class Upsample4d(nn.Module):
    def __init__(self, dim: int, dim_out: int, scale_factor=2):
        super().__init__()
        self.scale_factor = to_4tuple(scale_factor)
        self.conv = PseudoConv4d(dim, dim_out, kernel_size=3)

    def forward(self, x):
        B, C, T, X, Y, Z = x.shape
        st, sx, sy, sz = self.scale_factor
        if st > 1:
            x = x.permute(0, 3, 4, 5, 1, 2).reshape(B * X * Y * Z, C, T)
            x = F.interpolate(x, scale_factor=float(st), mode='nearest')
            T = x.shape[-1]
            x = x.reshape(B, X, Y, Z, C, T).permute(0, 4, 5, 1, 2, 3)
        if sx > 1 or sy > 1 or sz > 1:
            x = x.contiguous().permute(0, 2, 1, 3, 4, 5).reshape(B * T, C, X, Y, Z)
            x = F.interpolate(x, scale_factor=(float(sx), float(sy), float(sz)), mode='nearest')
            xyz_shape = x.shape[-3:]
            x = x.reshape(B, T, C, *xyz_shape).permute(0, 2, 1, 3, 4, 5)
        x = self.conv(x)
        return x


class InvMbConvLNBlock4D(nn.Module):
    """ViTamin-style inverse MBConv block over `(T, X, Y, Z)` volumes."""
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        stride: Union[int, Tuple[int, int, int, int]] = 1,
        drop_path: float = 0.,
        kernel_size: int = 3,
        norm_eps: float = 1e-6,
        act_layer: str = 'gelu',
        expand_ratio: float = 4.0,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.stride = to_4tuple(stride)
        mid_chs = make_divisible(out_chs * expand_ratio)

        if any(s > 1 for s in self.stride):
            self.shortcut = Upsample4d(in_chs, out_chs, scale_factor=self.stride)
        elif in_chs != out_chs:
            self.shortcut = PointwiseConv4d(in_chs, out_chs)
        else:
            self.shortcut = nn.Identity()

        self.pre_norm = LayerNormAct4d(in_chs, act_layer=act_layer, norm_eps=norm_eps, apply_act=False)
        self.conv1_1x1 = PointwiseConv4d(in_chs, mid_chs)
        self.act1 = _create_act(act_layer, inplace=True)
        self.act2 = _create_act(act_layer, inplace=True)
        self.conv2_kxk = DepthwiseConv4d(mid_chs, kernel_size=kernel_size)
        self.conv3_1x1 = PointwiseConv4d(mid_chs, out_chs)
        self.up = Upsample4d(out_chs, out_chs, scale_factor=self.stride) if any(s > 1 for s in self.stride) else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        x = self.pre_norm(x)
        x = self.conv1_1x1(x)
        x = self.act1(x)
        x = self.conv2_kxk(x)
        x = self.act2(x)
        x = self.conv3_1x1(x)
        x = self.up(x)
        return x

    def forward(self, x):
        shortcut = self.shortcut(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)
        x = self.drop_path(x) + shortcut
        return x


class InvStem4D(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        act_layer: str = 'gelu',
        norm_eps: float = 1e-6,
        bias: bool = True,
        scale_factor=2,
    ):
        super().__init__()
        self.grad_checkpointing = False
        self.conv1 = Upsample4d(in_chs, in_chs, scale_factor=scale_factor)
        self.norm1 = LayerNormAct4d(in_chs, act_layer=act_layer, norm_eps=norm_eps, apply_act=True)
        self.conv2 = PseudoConv4d(in_chs, out_chs, kernel_size=3, bias=bias)

    def forward(self, x):
        if self.grad_checkpointing:
            x = checkpoint(self.conv1, x, use_reentrant=False)
            x = self.norm1(x)
            x = checkpoint(self.conv2, x, use_reentrant=False)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.conv2(x)
        return x


class Stem4D(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        act_layer: str = 'gelu',
        norm_eps: float = 1e-6,
        bias: bool = True,
        stride: Union[int, Tuple[int, int, int, int]] = 2,
    ):
        super().__init__()
        self.grad_checkpointing = False
        self.out_chs = out_chs
        self.conv1 = PseudoConv4d(in_chs, out_chs, kernel_size=3, stride=stride, bias=bias)
        self.norm1 = LayerNormAct4d(out_chs, act_layer=act_layer, norm_eps=norm_eps, apply_act=True)
        self.conv2 = PseudoConv4d(out_chs, out_chs, kernel_size=3, bias=bias)

    def forward(self, x):
        if self.grad_checkpointing:
            x = checkpoint(self.conv1, x, use_reentrant=False)
            x = self.norm1(x)
            x = checkpoint(self.conv2, x, use_reentrant=False)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.conv2(x)
        return x


class Downsample4d(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        mode: str = 'avg_pool',
        pool_type: Optional[str] = None,
        bias: bool = True,
        stride: Union[int, Tuple[int, int, int, int]] = 2,
    ):
        super().__init__()
        if pool_type is not None:
            mode = pool_type
        self.mode = _normalize_shortcut_downsample_mode(mode, "mode")
        st, sx, sy, sz = to_4tuple(stride)
        if self.mode == 'avg_pool':
            self.temporal_pool = nn.AvgPool1d(kernel_size=3, stride=st, padding=1, count_include_pad=False)
            self.spatial_pool = nn.AvgPool3d(kernel_size=3, stride=(sx, sy, sz), padding=1, count_include_pad=False)
        elif self.mode == 'max_pool':
            self.temporal_pool = nn.MaxPool1d(kernel_size=3, stride=st, padding=1)
            self.spatial_pool = nn.MaxPool3d(kernel_size=3, stride=(sx, sy, sz), padding=1)
        else:
            self.downsample = PseudoConv4d(dim, dim_out, kernel_size=3, stride=stride, bias=bias)
            return
        if dim != dim_out:
            self.expand = PointwiseConv4d(dim, dim_out, bias=bias)
        else:
            self.expand = nn.Identity()

    def forward(self, x):
        if self.mode == 'conv':
            return self.downsample(x)
        B, C, T, X, Y, Z = x.shape
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * T, C, X, Y, Z)
        x = self.spatial_pool(x)
        xyz_shape = x.shape[-3:]
        x = x.reshape(B, T, C, *xyz_shape).permute(0, 2, 1, 3, 4, 5).contiguous()
        X2, Y2, Z2 = xyz_shape
        x = x.permute(0, 3, 4, 5, 1, 2).reshape(B * X2 * Y2 * Z2, C, T)
        x = self.temporal_pool(x)
        t_out = x.shape[-1]
        x = x.reshape(B, X2, Y2, Z2, C, t_out).permute(0, 4, 5, 1, 2, 3).contiguous()
        x = self.expand(x)
        return x


class StridedConv4d(nn.Module):
    """Project 4D feature maps to the transformer width with stride."""
    def __init__(
        self,
        kernel_size=3,
        stride: Union[int, Tuple[int, int, int, int]] = 2,
        in_chans=1,
        embed_dim=768,
    ):
        super().__init__()
        self.norm = LayerNorm4d(in_chans, eps=1e-6)
        self.proj = PseudoConv4d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        x = self.norm(x)
        x = self.proj(x)
        return x


class MbConvLNBlock4D(nn.Module):
    """4D counterpart of MbConvLNBlock with downsampling on the depthwise path."""
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        stride: Union[int, Tuple[int, int, int, int]] = 1,
        drop_path: float = 0.,
        kernel_size: int = 3,
        norm_eps: float = 1e-6,
        act_layer: str = 'gelu',
        expand_ratio: float = 4.0,
        grad_checkpointing: bool = False,
        shortcut_downsample: str = 'avg_pool',
        pool: Optional[str] = None,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.stride = to_4tuple(stride)
        if pool is not None:
            shortcut_downsample = pool
        self.shortcut_downsample = _normalize_shortcut_downsample_mode(
            shortcut_downsample, "shortcut_downsample"
        )
        mid_chs = make_divisible(out_chs * expand_ratio)

        if any(s > 1 for s in self.stride):
            self.shortcut = Downsample4d(
                in_chs,
                out_chs,
                mode=self.shortcut_downsample,
                stride=self.stride,
            )
        elif in_chs != out_chs:
            self.shortcut = PointwiseConv4d(in_chs, out_chs)
        else:
            self.shortcut = nn.Identity()

        self.pre_norm = LayerNormAct4d(in_chs, act_layer=act_layer, norm_eps=norm_eps, apply_act=False)
        self.conv1_1x1 = PointwiseConv4d(in_chs, mid_chs)
        self.act1 = _create_act(act_layer, inplace=True)
        self.act2 = _create_act(act_layer, inplace=True)
        self.conv2_kxk = DepthwiseConv4d(mid_chs, kernel_size=kernel_size, stride=self.stride)
        self.conv3_1x1 = PointwiseConv4d(mid_chs, out_chs)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def _forward_impl(self, x):
        x = self.pre_norm(x)
        x = self.conv1_1x1(x)
        x = self.act1(x)
        x = self.conv2_kxk(x)
        x = self.act2(x)
        x = self.conv3_1x1(x)
        return x

    def forward(self, x):
        shortcut = self.shortcut(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)
        x = self.drop_path(x) + shortcut
        return x


class MbConvStages4D(nn.Module):
    """4D analogue of ViTamin's convolutional stem and two-stage MBConv frontend."""
    def __init__(
        self,
        cfg: VitCfg,
        volume_size: Union[int, Tuple[int, int, int, int]] = (16, 64, 80, 64),
        in_chans: int = 1,
        grad_checkpointing: bool = False,
        shortcut_downsample: str = 'avg_pool',
        pool: Optional[str] = None,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.volume_size = to_4tuple(volume_size)
        if pool is not None:
            shortcut_downsample = pool
        self.shortcut_downsample = _normalize_shortcut_downsample_mode(
            shortcut_downsample, "shortcut_downsample"
        )
        self.stem = Stem4D(
            in_chs=in_chans,
            out_chs=cfg.stem_width,
            stride=cfg.stem_stride,
        )
        stages = []
        for s, dim in enumerate(cfg.embed_dim[:2]):
            blocks = []
            stage_in_chs = cfg.embed_dim[s - 1] if s > 0 else cfg.stem_width
            for d in range(cfg.depths[s]):
                blocks += [MbConvLNBlock4D(
                    in_chs=stage_in_chs if d == 0 else dim,
                    out_chs=dim,
                    stride=cfg.strides[s] if d == 0 else 1,
                    grad_checkpointing=grad_checkpointing,
                    shortcut_downsample=self.shortcut_downsample,
                )]
            stages += [nn.Sequential(*blocks)]
        self.stages = nn.ModuleList(stages)
        self.pool = StridedConv4d(
            stride=cfg.strides[2] if len(cfg.strides) > 2 else 2,
            in_chans=cfg.embed_dim[1],
            embed_dim=cfg.embed_dim[2],
        )

    def set_grad_checkpointing(self, enable: bool = True):
        self.grad_checkpointing = enable
        self.stem.grad_checkpointing = enable
        for stage in self.stages:
            for block in stage:
                if hasattr(block, 'grad_checkpointing'):
                    block.grad_checkpointing = enable

    def forward(self, x):
        x = self.stem(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for stage in self.stages:
                x = checkpoint_seq(stage, x)
            x = checkpoint(self.pool, x, use_reentrant=False)
        else:
            for stage in self.stages:
                x = stage(x)
            x = self.pool(x)
        return x


class InvMbConvLNBlock(nn.Module):
    """ Pre-Norm Conv Block - 1x1 - kxk - 1x1, w/ inverted bottleneck (expand)
    """
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        stride: Union[int, Tuple[int, int]] = 1,
        drop_path: float = 0.,
        kernel_size: int = 3,
        norm_layer: str = 'layernorm2d',
        norm_eps: float = 1e-6,
        act_layer: str = 'gelu',
        expand_ratio: float = 4.0,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.stride, self.in_chs, self.out_chs = stride, in_chs, out_chs
        mid_chs = make_divisible(out_chs * expand_ratio)
        prenorm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)

        stride_t = to_2tuple(stride)
        if stride_t[0] > 1 or stride_t[1] > 1:
            self.shortcut = Upsample2d(in_chs, out_chs, scale_factor=stride)
        elif in_chs != out_chs:
            self.shortcut = nn.Conv2d(in_chs, out_chs, 1, bias=True)
        else:
            self.shortcut = nn.Identity()

        self.pre_norm = prenorm_act_layer(in_chs, apply_act=False)

        self.conv1_1x1 = create_conv2d(in_chs, mid_chs, 1, stride=1, bias=True)
        self.act1 = _create_act(act_layer, inplace=True)
        self.act2 = _create_act(act_layer, inplace=True)

        self.up = Upsample2d(mid_chs, mid_chs, scale_factor=stride) if (stride_t[0] > 1 or stride_t[1] > 1) else nn.Identity()
        self.conv2_kxk = create_conv2d(mid_chs, mid_chs, kernel_size, stride=1, dilation=1, groups=mid_chs, bias=True)
        self.conv3_1x1 = create_conv2d(mid_chs, out_chs, 1, bias=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def init_weights(self, scheme=''):
        named_apply(partial(_init_conv, scheme=scheme), self)

    def _forward_impl(self, x):
        """Forward pass suitable for activation checkpointing."""
        x = self.pre_norm(x)

        # 1x1 expansion conv & act
        x = self.conv1_1x1(x)
        x = self.act1(x)
        x = self.up(x)

        # (strided) depthwise 3x3 conv & act
        x = x.contiguous()
        x = self.conv2_kxk(x)
        x = self.act2(x)

        # 1x1 linear projection to output width
        x = self.conv3_1x1(x)
        return x

    def forward_masked(self, x, mask):
        shortcut = apply_spatial(self.shortcut, x, mask)
        for module in (self.pre_norm, self.conv1_1x1, self.act1, self.up,
                       self.conv2_kxk, self.act2, self.conv3_1x1):
            x = apply_spatial(module, x.contiguous(), mask)
        return mask_spatial(self.drop_path(x) + shortcut, mask)

    def forward(self, x):
        shortcut = self.shortcut(x)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)

        x = self.drop_path(x) + shortcut
        return x


class InvStem(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        act_layer: str = 'gelu',
        norm_layer: str = 'layernorm2d',
        norm_eps: float = 1e-6,
        bias: bool = True,
        scale_factor: int = 2,
    ):
        super().__init__()
        self.grad_checkpointing = False
        norm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)
        self.out_chs = out_chs
        hidden_chs = max(in_chs // 2, out_chs)
        self.conv1 = Upsample2d(in_chs, in_chs, scale_factor=scale_factor)
        self.norm1 = norm_act_layer(in_chs)
        self.conv2 = create_conv2d(in_chs, hidden_chs, 3, stride=1, bias=bias)
        # self.conv2 = create_conv2d(in_chs, out_chs, 3, stride=1, bias=bias)

        self.norm2 = norm_act_layer(hidden_chs)
        self.conv3 = create_conv2d(hidden_chs, out_chs, 3, stride=1, bias=bias)
        named_apply(_init_conv, self)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv3(x)
        return x

    def forward_masked(self, x, mask):
        for name in ('conv1', 'norm1', 'conv2', 'norm2', 'conv3'):
            module = getattr(self, name, None)
            if module is not None:
                x = apply_spatial(module, x, mask)
        return x

    def forward(self, x):
        if self.grad_checkpointing:
            x = checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)

        return x
