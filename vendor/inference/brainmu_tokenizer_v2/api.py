"""Load a tokenizer, encode observations to token ids, decode ids back.

The model, its weights check and its encode / decode are the vendored training source
(``_vendor/modeling/unitok``). This module exposes the inference interface:

* strict FP32 around every call: float32 matmul precision ``highest``, cuDNN and cuBLAS TF32 off,
  autocast off; the caller's settings are restored afterwards. Some GPU environments enable TF32 by default; the training code pins the encoder stem,
  attention backend and matmul precision of ``encode`` itself, but the decoder convolutions follow
  the caller's cuDNN setting;
* a token is the combination of 8 codebook ids (8 codebooks x 4,096 codes), listed in global
  row-major order of the token grid; cells without any observed value produce no token;
* one :class:`Encoded` per observation, split from the batched call.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from . import preprocess as pp
from ._vendor.modeling.unitok.load import load_tokenizer
from .checkpoints import load_public_model, public_checkpoint

N_CODEBOOKS = 8
CODEBOOK_SIZE = 4096
CODE_DIM = 8


@contextmanager
def strict_fp32():
    """IEEE FP32 for everything inside; restores the caller's precision flags."""
    saved = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
             torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cuda.matmul.allow_tf32 = saved[1]
        torch.backends.cudnn.allow_tf32 = saved[2]


@dataclass
class Encoded:
    """Tokens of one observation.

    ``ids``: ``[n_tokens, 8]`` int64, codebook ids (each in 0..4095) of every token, in global
    row-major order of the token grid. ``token_mask``: ``[prod(grid)]`` bool, which grid cells hold a
    token (``token_mask.sum() == n_tokens``). ``grid``: token grid shape (EEG: ``(32, 480)`` = canvas
    rows / 8 x canvas samples / 8). ``coordinates``: ``[n_tokens, len(grid)]`` grid index of every
    token. ``prequant``: ``[n_tokens, 64]`` float32, the projection before quantization.
    Each ID selects the nearest code for one normalized 8-dimensional slice. Optional
    ``encoder_features`` holds the final normalized encoder states ``[n_tokens, 1024]``
    before projection, in the same token order.
    """

    entry: str
    ids: torch.Tensor
    token_mask: torch.Tensor
    grid: tuple
    coordinates: torch.Tensor
    prequant: torch.Tensor
    encoder_features: torch.Tensor | None = None

    @property
    def n_tokens(self) -> int:
        return int(self.ids.shape[0])

    def dense_ids(self, fill: int = -1) -> torch.Tensor:
        """``[8, *grid]`` ids, ``fill`` where a cell holds no token."""
        out = torch.full((N_CODEBOOKS, int(np.prod(self.grid))), fill, dtype=self.ids.dtype, device=self.ids.device)
        out[:, self.token_mask] = self.ids.T
        return out.view(N_CODEBOOKS, *self.grid)


#: Metadata-free compatibility allowlist for released assets trained with whole-canvas windows on every grid entry
#: (scalp EEG / iEEG 15,360 tokens, MEG 14,400). New exports declare ``encoding_spec.json``
#: ``window_token_budget`` instead, so their selection never depends on the weights hash. On the other grid entries
#: the registry budget (``max_tokens``) already equals the whole canvas. A metadata-free asset outside this set is
#: limited to the registry budget on an entry whose whole canvas is larger.
FULL_WINDOW_ASSETS = {
    "46ee82ad8f13b152f353be8d86065c72c75051d3a48fd28956d82cd21fa98e1b",   # human EMA
    "da377c25e5a73e1d5003a7227cba4e9eb55c0f7ba998b7e8e993cfb437ebc021",   # monkey EMA
}


def _window_token_budget_map(spec: dict, entries: dict) -> dict[str, int] | None:
    """Validate the optional top-level per-entry training budget of a new asset.

    The field is absent from released assets. When present, its values replace the hash-based
    legacy policy for grid entries; an entry omitted from the map keeps the registry cap. An empty
    map therefore selects registry budgets everywhere. Values follow training's supported range:
    ``entry.max_tokens <= budget <= whole-canvas tokens``.
    """
    if "window_token_budget" not in spec:
        return None
    raw = spec["window_token_budget"]
    if not isinstance(raw, dict):
        raise ValueError("encoding_spec.window_token_budget must be an object mapping entry keys to token counts")
    budgets = {}
    for key, value in raw.items():
        if not isinstance(key, str) or key not in entries:
            raise ValueError(f"encoding_spec.window_token_budget names unknown entry {key!r}")
        entry = entries[key]
        if entry.layout != "grid_2d" or key == "behavior/continuous":
            raise ValueError(f"encoding_spec.window_token_budget does not apply to entry {key!r} "
                             f"(layout={entry.layout})")
        full = pp.full_window_tokens(entry)
        if type(value) is not int or not entry.max_tokens <= value <= full:
            raise ValueError(f"encoding_spec.window_token_budget[{key!r}] must be an integer in "
                             f"{entry.max_tokens}..{full}, got {value!r}")
        budgets[key] = value
    return budgets


class Tokenizer:
    """One delivered tokenizer route (human, monkey, mouse or behavior)."""

    def __init__(self, model, directory: Path, *, public: tuple[str, str] | None = None):
        self.model = model
        self.directory = directory
        if public is None:
            spec = json.loads((directory / "encoding_spec.json").read_text())
            self.sha256 = json.loads((directory / "COMPLETE.json").read_text())["sha256"]
        else:
            route, self.sha256 = public
            spec = {"species": route, "weight_state": "ema", "encoding": model.encoding_spec()}
        self.species = spec["species"]
        self.weight_state = spec["weight_state"]
        self.step = spec.get("step")
        self.encoding_spec = spec
        self.window_token_budget = _window_token_budget_map(spec, model.entries)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def entries(self) -> list[str]:
        return list(self.model.entries)

    def entry(self, key: str):
        if key not in self.model.entries:
            raise KeyError(f"{key!r} is not an entry of the {self.species} tokenizer: {self.entries}")
        return self.model.entries[key]

    # --- preprocessing ---------------------------------------------------------------------

    def prepare(self, key: str, data=None, fs: float | None = None, *, groups: Sequence[pp.GroupSignal] | None = None,
                unit: str | None = None, channel_names=None, rate_hz: float | None = None,
                window_start_s: float = 0.0, n_time: int | None = None, valid=None,
                static_response: int | None = None, window: str | None = None, **kwargs):
        """Raw arrays -> list of :class:`~brainmu_tokenizer_v2.preprocess.Prepared` canvases.

        Grid entries: either ``data`` ``[channels, samples]`` + ``fs`` (one sensor group, the entry's
        main group) or ``groups=[GroupSignal, ...]``. Returns one canvas per row block.
        Behavior: ``prepare(key, data, fs, variable=..., unit=...)`` returns a one-element list.
        ``static_response=i`` reads column ``i`` of stimulus-response data (see ``prepare_grid``).
        Window: a new asset's ``window_token_budget`` determines the longest grid window; legacy assets retain
        the full-window / registry-cap policy. Give ``n_time`` for a shorter one. ``window`` is accepted for code
        written for 1.1.0 only: ``"training"`` / ``"full"`` mean the asset's maximum window; the shorter
        ``"default"`` window of 1.1.0 was removed in 1.2.0 (pass ``n_time``).
        """
        if window not in (None, "full", "training"):
            raise ValueError(f"window={window!r}: the library reads the full window only (the shorter default window of "
                             "1.1.0 was removed in 1.2.0); pass n_time for a shorter window")
        e = self.entry(key)
        if key == "behavior/continuous":
            return [pp.prepare_behavior(e, kwargs.pop("variable"), data, fs=fs, unit=unit or "au", **kwargs)]
        if e.layout == "volume_4d":
            return [pp.prepare_volume(e, **kwargs)]
        if groups is None:
            name = kwargs.pop("group", None) or next(iter(e.accepts_groups))
            groups = [pp.GroupSignal(name=name, data=data, fs=fs, unit=unit, channel_names=channel_names,
                                     valid=valid, **kwargs)]
        elif kwargs:
            raise TypeError(f"unexpected arguments with groups=: {sorted(kwargs)}")
        return pp.prepare_grid(e, groups, rate_hz=rate_hz, window_start_s=window_start_s, n_time=n_time,
                               static_response=static_response, max_tokens=self.window_tokens(key))

    def window_tokens(self, key: str) -> int:
        """Token budget of one dynamic window of this asset on entry ``key``.

        New assets declare their per-entry training budgets in ``encoding_spec.json``.  Without that field,
        released assets keep the exact historical policy: whole canvas for ``FULL_WINDOW_ASSETS`` and entries
        whose registry budget is already the whole canvas, otherwise the registry's ``max_tokens``.
        """
        e = self.entry(key)
        if e.layout != "grid_2d" or key == "behavior/continuous":
            return int(e.max_tokens)
        if self.window_token_budget is not None:
            return self.window_token_budget.get(key, int(e.max_tokens))
        full = pp.full_window_tokens(e)
        return int(full if self.sha256 in FULL_WINDOW_ASSETS else min(full, e.max_tokens))

    # --- encode / decode ---------------------------------------------------------------------

    def _samples(self, prepared: Sequence[pp.Prepared]):
        keys = {p.entry for p in prepared}
        if len(keys) != 1:
            raise ValueError(f"one entry per call, got {sorted(keys)}")
        device = self.device
        return keys.pop(), [dict(input=torch.from_numpy(np.ascontiguousarray(p.input)).to(device),
                                 mask=torch.from_numpy(np.ascontiguousarray(p.mask)).to(device)) for p in prepared]

    def encode(self, prepared: Sequence[pp.Prepared] | pp.Prepared, *, batch: bool = True,
               return_encoder_features: bool = False) -> list[Encoded]:
        """Token ids of every observation. ``batch=False`` encodes one observation per call.

        Set return_encoder_features to retain the normalized final encoder vectors
        before the 64-dimensional quantization projection. Each row corresponds to one token.

        Batched and one-by-one encoding agree exactly in FP32 for the delivered assets on the
        evaluation cohort, but the training code does not guarantee batch-shape invariance; when
        exact reproducibility across batch compositions matters, use ``batch=False``."""
        if isinstance(prepared, pp.Prepared):
            prepared = [prepared]
        if not batch:
            return [self.encode([p], return_encoder_features=return_encoder_features)[0] for p in prepared]
        key, samples = self._samples(prepared)
        with strict_fp32():
            out = self.model.encode(key, samples, return_encoder_features=return_encoder_features)
        bounds = out["cu_seqlens"].tolist()
        encoded = []
        for i in range(len(samples)):
            a, b = bounds[i], bounds[i + 1]
            encoded.append(Encoded(entry=key, ids=out["ids"][a:b], token_mask=out["token_mask"][i],
                                   grid=tuple(out["grid"]), coordinates=out["coordinates"][a:b],
                                   prequant=out["prequant"][a:b],
                                   encoder_features=out["encoder_features"][a:b] if return_encoder_features else None))
        return encoded

    def decode(self, encoded: Sequence[Encoded] | Encoded, masks=None) -> list[np.ndarray]:
        """Window-normalized reconstruction of every observation from its ids alone.

        ``masks``: observation masks (the :class:`Prepared` objects or bool arrays); values outside
        them are zero. Default: the token cells (whole 8x8 cells of every token)."""
        if isinstance(encoded, Encoded):
            encoded = [encoded]
        keys = {e.entry for e in encoded}
        if len(keys) != 1:
            raise ValueError(f"one entry per call, got {sorted(keys)}")
        key = keys.pop()
        entry = self.entry(key)
        device = self.device
        if masks is None:
            masks = [self.cell_mask(e) for e in encoded]
        masks = [torch.as_tensor(np.ascontiguousarray(m.mask if isinstance(m, pp.Prepared) else m)).to(device)
                 for m in masks]
        batch = dict(ids=torch.cat([e.ids for e in encoded]).to(device),
                     token_mask=torch.stack([e.token_mask for e in encoded]).to(device),
                     grid=encoded[0].grid)
        with strict_fp32():
            values = self.model.decode(key, batch, masks)
        return [v.detach().float().cpu().numpy() for v in values]

    @torch.no_grad()
    def decoder_features(self, encoded: Sequence[Encoded] | Encoded, *, stage: str = "decoder") -> list[torch.Tensor]:
        """Frozen decoder-path representation of every token, computed from its ids alone.

        ``stage="post"``: the post-quantization projection of the code vectors (1024 dims, the decoder's input);
        ``stage="decoder"``: the output of the shared decoder transformer and its final norm (1024 dims, the
        input of the entry's CNN decoder, i.e. what the decoder unfolds back into the canvas). One
        ``[n_tokens, 1024]`` float32 tensor per observation, tokens in the order of ``Encoded.ids``. Strict FP32."""
        from ._vendor.modeling.unitok.asset import _rope_args
        from ._vendor.modeling.unitok.varlen import rope_from_coords, tokens_from_mask
        if stage not in ("post", "decoder"):
            raise ValueError("stage must be 'post' or 'decoder'")
        if isinstance(encoded, Encoded):
            encoded = [encoded]
        keys = {e.entry for e in encoded}
        if len(keys) != 1:
            raise ValueError(f"one entry per call, got {sorted(keys)}")
        key = keys.pop()
        m = self.model
        entry = m.entries[key]
        ids = torch.cat([e.ids for e in encoded]).to(self.device)
        token_mask = torch.stack([e.token_mask for e in encoded]).to(self.device)
        with strict_fp32():
            values = m.quantizer.idx_to_f(ids.T.unsqueeze(0))[0]
            valid = tokens_from_mask(values, token_mask, encoded[0].grid)
            x = m.post_quant_proj.forward_varlen(values, valid.layout)
            if stage == "decoder":
                x = m.shared_decoder_norm_pre(x)
                coords, bases = _rope_args(entry, valid.coords)
                cos, sin = rope_from_coords(coords, 64, bases, dtype=x.dtype)
                for block in m.shared_decoder_blocks:
                    x = block.forward_varlen(x, valid.layout, cos, sin, "auto")
                x = m.shared_decoder_norm(x)
        bounds = valid.layout.cu_seqlens.tolist()
        return [x[bounds[i]:bounds[i + 1]].detach() for i in range(len(encoded))]

    def cell_mask(self, encoded: Encoded) -> np.ndarray:
        """Canvas mask covering every cell that holds a token."""
        entry = self.entry(encoded.entry)
        cells = encoded.token_mask.view(*encoded.grid).cpu().numpy()
        for axis, p in enumerate(entry.patch):
            cells = np.repeat(cells, p, axis=axis)
        return np.broadcast_to(cells, (entry.in_channels, *entry.canvas)).copy()

    @torch.no_grad()
    def codebook_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        """``[n, 8]`` ids -> ``[n, 64]`` code vectors (8 unit-norm 8-dim codes, concatenated)."""
        with strict_fp32():
            return self.model.quantizer.idx_to_f(ids.T.unsqueeze(0).to(self.device))[0].detach()

    @torch.no_grad()
    def codebooks(self) -> torch.Tensor:
        """``[8, 4096, 8]`` unit-norm code vectors (the lookup table of :meth:`codebook_vectors`)."""
        with strict_fp32():
            return torch.stack([book.codebook.get_norm_weight() for book in self.model.quantizer.codebooks]).detach()


def load(directory: str | Path, *, device: str | torch.device = "cpu") -> Tokenizer:
    """Load a BrainToken 1221 directory (``config.json``, ``model.safetensors``) or a legacy
    release (``ema.safetensors``, ``encoding_spec.json``, ``COMPLETE.json``). Both formats verify
    the weights' SHA-256 before model construction. The directory is read-only.
    """
    root = Path(directory)
    public = public_checkpoint(root)
    with strict_fp32():
        if public is None:
            model = load_tokenizer(root, device=device)
        else:
            model = load_public_model(root, *public, device=device)
    # Keep requires_grad unchanged to preserve the Conv3d kernel selection for fMRI.
    # Encoding and decoding run under no_grad.
    model.eval()
    return Tokenizer(model, root, public=public)
