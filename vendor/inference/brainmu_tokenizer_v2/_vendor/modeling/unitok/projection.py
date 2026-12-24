"""FP32 attention projection, with the Monkey v3 weight layout."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention
from .cnn import GeGluMlp

def validate_projection_mask(x, mask):
    if mask is not None and (mask.dtype != torch.bool or mask.shape != x.shape[:2]):
        raise ValueError("projection requires a bool (B,N) mask")

class PlainAttention(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        if in_dim > out_dim:
            # assert in_dim // num_heads == out_dim
            self.head_dim = in_dim // num_heads
            self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
            self.q_bias = nn.Parameter(torch.zeros(in_dim))
            self.v_bias = nn.Parameter(torch.zeros(in_dim))
            self.register_buffer('zero_k_bias', torch.zeros(in_dim))
        else:
            # assert out_dim // num_heads == in_dim
            self.head_dim = out_dim // num_heads
            self.qkv = nn.Linear(in_dim, out_dim * 3, bias=False)
            self.q_bias = nn.Parameter(torch.zeros(out_dim))
            self.v_bias = nn.Parameter(torch.zeros(out_dim))
            self.register_buffer('zero_k_bias', torch.zeros(out_dim))

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.scale = self.head_dim ** -0.5
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor, token_mask=None) -> torch.Tensor:
        validate_projection_mask(x, token_mask)
        mask = token_mask
        if mask is not None and bool(mask.all()):
            mask = None
        if mask is not None:
            x = x.masked_fill(~mask[..., None], 0)
        B, N, _ = x.shape
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if mask is None:
            x = scaled_dot_product_attention(q, k, v)
        else:
            safe = mask.clone()
            safe[~safe.any(1), 0] = True
            x = scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None, :])
        if self.in_dim > self.out_dim:
            x = torch.mean(x, dim=1)
            if self.in_dim // self.num_heads != self.out_dim:
                x = nn.functional.adaptive_avg_pool1d(x, self.out_dim)
        else:
            x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        return x if mask is None else x.masked_fill(~mask[..., None], 0)


    def forward_varlen(self, x: torch.Tensor, layout) -> torch.Tensor:
        """Segment-local attention over flat ``(N, in_dim)`` valid tokens."""
        from .varlen import varlen_attention

        n = x.shape[0]
        qkv = F.linear(input=x, weight=self.qkv.weight,
                       bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
        q, k, v = qkv.reshape(n, 3, self.num_heads, self.head_dim).unbind(1)
        out = varlen_attention(q, k, v, layout)  # (N, H, head_dim)
        if self.in_dim > self.out_dim:
            out = out.mean(dim=1)
            if self.in_dim // self.num_heads != self.out_dim:
                out = nn.functional.adaptive_avg_pool1d(out[None], self.out_dim)[0]
        else:
            out = out.reshape(n, -1)
        return self.proj(out)


class AttnProjection(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, norm_layer=nn.LayerNorm, mlp_ratio=2):
        super().__init__()
        assert out_dim % in_dim == 0 or in_dim % out_dim == 0
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm1 = norm_layer(in_dim)
        self.attn = PlainAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = norm_layer(in_dim)

        self.norm2 = norm_layer(out_dim)
        hidden_dim = int(out_dim * mlp_ratio)
        self.mlp = GeGluMlp(
            in_features=out_dim,
            hidden_features=hidden_dim
        )

    def forward(self, x, token_mask=None):
        validate_projection_mask(x, token_mask)
        if token_mask is None or bool(token_mask.all()):
            x = self.proj(self.norm3(x)) + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))
        x = x.masked_fill(~token_mask[..., None], 0)
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x), token_mask=token_mask)
        x = x + self.mlp(self.norm2(x))
        return x.masked_fill(~token_mask[..., None], 0)


    def forward_varlen(self, x: torch.Tensor, layout) -> torch.Tensor:
        """Projection over flat valid tokens; no padding exists to mask."""
        if x.ndim != 2 or x.shape[0] != layout.total:
            raise ValueError("forward_varlen expects flat (N, in_dim) tokens matching the layout")
        x = self.proj(self.norm3(x)) + self.attn.forward_varlen(self.norm1(x), layout)
        return x + self.mlp(self.norm2(x))
