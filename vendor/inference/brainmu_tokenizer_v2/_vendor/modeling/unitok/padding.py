"""Mask contracts shared by tokenizer projection and spatial reconstruction.

New tokenizers exclude padding from projections and intermediate CNN layers.
Verified frozen assets can retain the exact zero-canvas function they learned.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def project_valid_tokens(tokens, mask, projection):
    if mask is None:
        return projection(tokens)
    if tuple(mask.shape) != tuple(tokens.shape[:2]):
        raise ValueError("projection mask must match token batch and length")
    mask = mask.to(device=tokens.device, dtype=torch.bool)
    if getattr(projection, "asset_projection_padding", None) in (
        "training_zero_canvas_v1", "training_packed_rows_v1"
    ):
        # The released Mouse post-VQ attention was trained on the full canvas
        # with zeros at invalid positions, followed by output masking.
        clean = tokens.masked_fill(~mask.unsqueeze(-1), 0)
        return projection(clean).masked_fill(~mask.unsqueeze(-1), 0)
    if bool(mask.all().item()):
        return projection(tokens)
    rows = []
    for index in range(tokens.shape[0]):
        keep = mask[index].nonzero(as_tuple=True)[0]
        if keep.numel():
            valid = projection(tokens[index : index + 1].index_select(1, keep))[0]
            rows.append(
                valid.new_zeros(tokens.shape[1], valid.shape[-1]).index_copy(
                    0, keep, valid
                )
            )
        else:
            # Keep the parameters in autograd on empty local modality batches.
            empty = projection(tokens.new_zeros(1, 1, tokens.shape[-1]))
            rows.append((empty * 0).expand(1, tokens.shape[1], -1)[0])
    return torch.stack(rows)


def mask_spatial(x, mask):
    if mask is None:
        return x
    valid = F.interpolate(mask.float(), size=x.shape[-2:], mode="nearest").bool()
    return x.masked_fill(~valid, 0)


def apply_spatial(module, x, mask):
    """Propagate the original patch mask through every spatial mixing layer."""
    if mask is None:
        return module(x)
    x = mask_spatial(x, mask)
    if isinstance(module, nn.Sequential):
        for child in module:
            x = apply_spatial(child, x, mask)
    elif hasattr(module, "forward_masked"):
        x = module.forward_masked(x, mask)
    else:
        x = module(x)
    return mask_spatial(x, mask)


def decoder_token_mask(token_mask, attn_mask, batch, length, num_query, device):
    if token_mask is None and attn_mask is not None:
        allowed = (
            attn_mask if attn_mask.dtype == torch.bool else torch.isfinite(attn_mask)
        )
        if allowed.ndim != 4 or allowed.shape[-1] != length:
            raise ValueError("decoder attention mask must have shape (B,H,Q,L)")
        token_mask = allowed.any(dim=(1, 2))[:, num_query:]
    if token_mask is None:
        return None
    mask = token_mask.to(device=device, dtype=torch.bool)
    if mask.shape == (1, length - num_query) and batch != 1:
        mask = mask.expand(batch, -1)
    if mask.shape != (batch, length - num_query):
        raise ValueError("decoder token mask must match the full patch grid")
    return mask


def decoder_attention_mask(token_mask, attn_mask, num_query):
    if token_mask is None:
        return attn_mask
    if bool(token_mask.all().item()):
        # Preserve the training kernel choice: an unnecessary all-true mask
        # can select a different SDPA backend and amplify BF16 rounding.
        return attn_mask
    keys = F.pad(token_mask, (num_query, 0), value=True)[:, None, None, :]
    if attn_mask is None:
        combined = keys
    elif attn_mask.dtype == torch.bool:
        combined = attn_mask & keys
    else:
        combined = attn_mask.masked_fill(~keys, float("-inf"))
    # A numerical key for empty samples must survive an all-false caller mask.
    # It never changes the original token_mask used by the CNN/output path.
    empty = ~token_mask.any(dim=1)
    if bool(empty.any().item()):
        combined = combined.clone()
        combined[empty, ..., 0] = True if combined.dtype == torch.bool else 0.0
    return combined


def decode_spatial_features(decoder, x, height, width, token_mask):
    batch, _, channels = x.shape
    x = x.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
    preserve_training = getattr(decoder, 'asset_spatial_padding', None) == 'training_attention_only_v1'
    mask = None if token_mask is None or preserve_training else token_mask.reshape(batch, 1, height, width)
    if mask is not None and bool(mask.all().item()):
        mask = None
    for stage in (decoder.up_conv1, decoder.up_conv2, decoder.up_conv3):
        # Preserve the original per-block checkpoint granularity.
        modules = tuple(stage) if isinstance(stage, nn.Sequential) else (stage,)
        for module in modules:
            if decoder.grad_ckpt and torch.is_grad_enabled():
                x = checkpoint(apply_spatial, module, x, mask, use_reentrant=False)
            else:
                x = apply_spatial(module, x, mask)
    return x, mask


def signal_mask(x, channel_mask=None, time_mask=None):
    mask = torch.ones_like(x, dtype=torch.bool)
    if channel_mask is not None:
        mask = mask & (channel_mask.to(x.device) > 0)[:, :, None]
    if time_mask is not None:
        mask = mask & (time_mask.to(x.device) > 0)[:, None, :]
    return mask[:, None]


def require_prefix_time_mask(mask):
    if mask is None:
        return
    valid = mask > 0
    if bool((valid[:, 1:] & ~valid[:, :-1]).any().item()):
        raise ValueError(
            "time mask must be a valid prefix followed by padding; interior holes are unsupported"
        )


def project_valid_grid(tokens, mask, projection, grid_shape, chunk_shape=None):
    """Use the same projection context as the encoder's canonical 2D chunks."""
    if getattr(projection, "asset_projection_padding", None) in (
        "training_zero_canvas_v1", "training_packed_rows_v1"
    ):
        return _project_training_canvas(tokens, mask, projection, grid_shape, chunk_shape)
    if chunk_shape is None or grid_shape is None:
        return project_valid_tokens(tokens, mask, projection)
    height, width = (int(v) for v in grid_shape)
    chunk_h, chunk_w = (int(v) for v in chunk_shape)
    if height <= chunk_h and width <= chunk_w:
        return project_valid_tokens(tokens, mask, projection)
    batch, length, channels = tokens.shape
    if length != height * width or min(chunk_h, chunk_w) <= 0:
        raise ValueError("invalid projection grid/chunk shape")
    canvas = tokens.reshape(batch, height, width, channels)
    mask_grid = None if mask is None else mask.reshape(batch, height, width)
    rows = []
    for h in range(0, height, chunk_h):
        columns = []
        for w in range(0, width, chunk_w):
            block = canvas[:, h : h + chunk_h, w : w + chunk_w]
            bh, bw = block.shape[1:3]
            keep = (
                None
                if mask_grid is None
                else mask_grid[:, h : h + chunk_h, w : w + chunk_w].reshape(batch, -1)
            )
            projected = project_valid_tokens(
                block.reshape(batch, -1, channels), keep, projection
            )
            columns.append(projected.reshape(batch, bh, bw, -1))
        rows.append(torch.cat(columns, dim=2))
    return torch.cat(rows, dim=1).reshape(batch, length, -1)


def _project_training_canvas(tokens, mask, projection, grid_shape, chunk_shape):
    """Restore each trained zero canvas before post-VQ attention, then crop."""
    if grid_shape is None or chunk_shape is None:
        raise ValueError("Recorded projection requires explicit grid and training canvas")
    height, width = map(int, grid_shape)
    chunk_h, chunk_w = map(int, chunk_shape)
    batch, length, channels = tokens.shape
    if min(height, width, chunk_h, chunk_w) <= 0 or height * width != length:
        raise ValueError("Invalid recorded projection grid/canvas")
    if mask is None:
        mask = torch.ones(batch, length, device=tokens.device, dtype=torch.bool)
    if tuple(mask.shape) != (batch, length):
        raise ValueError("Projection mask must match token batch and length")
    canvas = tokens.reshape(batch, height, width, channels)
    masks = mask.to(device=tokens.device, dtype=torch.bool).reshape(batch, height, width)
    rows = []
    for h in range(0, height, chunk_h):
        columns = []
        for w in range(0, width, chunk_w):
            block = canvas[:, h:h + chunk_h, w:w + chunk_w]
            bh, bw = block.shape[1:3]
            block = F.pad(block, (0, 0, 0, chunk_w - bw, 0, chunk_h - bh))
            keep = F.pad(masks[:, h:h + bh, w:w + bw],
                         (0, chunk_w - bw, 0, chunk_h - bh), value=False)
            if getattr(projection, "asset_projection_padding", None) == "training_packed_rows_v1":
                # Human training packs valid channel rows, preserving the full
                # time axis (including zero time padding) before post-VQ attention.
                row_indexes = [k.any(dim=-1).nonzero(as_tuple=True)[0] for k in keep]
                packed_h = max(1, max(index.numel() for index in row_indexes))
                packed_blocks = []
                packed_masks = []
                for i, index in enumerate(row_indexes):
                    packed_blocks.append(F.pad(block[i].index_select(0, index),
                        (0, 0, 0, 0, 0, packed_h - index.numel())))
                    packed_masks.append(F.pad(keep[i].index_select(0, index),
                        (0, 0, 0, packed_h - index.numel()), value=False))
                projected = project_valid_tokens(
                    torch.stack(packed_blocks).reshape(batch, -1, channels),
                    torch.stack(packed_masks).reshape(batch, -1), projection)
                projected = projected.reshape(batch, packed_h, chunk_w, -1)
                result = torch.stack([
                    projected.new_zeros(chunk_h, chunk_w, projected.shape[-1]).index_copy(
                        0, index, projected[i, :index.numel()])
                    for i, index in enumerate(row_indexes)
                ])
            else:
                result = project_valid_tokens(block.reshape(batch, -1, channels),
                                              keep.reshape(batch, -1), projection)
            columns.append(result.reshape(batch, chunk_h, chunk_w, -1)[:, :bh, :bw])
        rows.append(torch.cat(columns, dim=2))
    return torch.cat(rows, dim=1).reshape(batch, length, -1)


def spatial_head(module, x, mask, grad_ckpt=False):
    if grad_ckpt and torch.is_grad_enabled():
        return checkpoint(apply_spatial, module, x, mask, use_reentrant=False)
    return apply_spatial(module, x, mask)
