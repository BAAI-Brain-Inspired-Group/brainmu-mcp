"""Encode prepared recordings, reconstruct signals and extract frozen features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from ._model.network import BrainTokenModel, coordinates, patch_mask
from ._model.quantization import CODEBOOK_SIZE, N_CODEBOOKS
from ._precision import strict_fp32
from ._validation import PreprocessError
from .preprocess import (
    GroupSignal,
    Prepared,
    prepare_behavior,
    prepare_grid,
    prepare_volume,
)
from .registry import Entry


@dataclass
class Encoded:
    """One sparse grid in row-major order.

    Each of the N observed patches has eight integer IDs. The Boolean token mask
    selects these patches from the flattened grid. The optional [N, 64] prequant
    tensor holds the encoder output before quantization and is absent when
    restoring tokens from IDs.
    """

    entry: str
    ids: Tensor
    token_mask: Tensor
    grid: tuple[int, ...]
    coordinates: Tensor
    prequant: Tensor | None
    checkpoint_sha256: str

    @property
    def n_tokens(self) -> int:
        return self.ids.shape[0]

    def dense_ids(self, fill: int = -1) -> Tensor:
        """Return [8, *grid] with a sentinel value in unobserved cells."""
        values = self.ids.new_full((N_CODEBOOKS, self.token_mask.numel()), fill)
        values[:, self.token_mask] = self.ids.T
        return values.view(N_CODEBOOKS, *self.grid)


def _batch(items, kind):
    if isinstance(items, kind):
        return [items]
    items = list(items)
    if not items:
        raise ValueError("Provide at least one window")
    if not all(isinstance(item, kind) for item in items):
        raise TypeError(f"Expected {kind.__name__} objects")
    if len({item.entry for item in items}) != 1:
        raise ValueError("Use one input type per batch")
    return items


class Tokenizer:
    """A pretrained BrainToken checkpoint and its input definitions."""

    def __init__(self, model: BrainTokenModel, directory: Path, config: dict):
        self.model = model
        self.directory = directory
        self.species = config["tokenizer"]
        self.sha256 = config["weights"]["sha256"]
        self.weight_state = config["weights"]["state"]

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def entries(self) -> list[str]:
        return list(self.model.entries)

    def entry(self, key: str) -> Entry:
        """Return the input definition, including groups, units and patch shape."""
        if key not in self.model.entries:
            raise KeyError(
                f"{key!r} is unavailable for {self.species}. Choose from {self.entries}."
            )
        return self.model.entries[key]

    def window_tokens(self, key: str) -> int:
        """Maximum number of token positions in an input window."""
        return self.entry(key).max_tokens

    def prepare(
        self,
        key: str,
        data=None,
        fs: float | None = None,
        *,
        groups: Sequence[GroupSignal] | None = None,
        group: str | None = None,
        unit: str | None = None,
        channel_names=None,
        valid=None,
        rate_hz: float | None = None,
        window_start_s: float = 0.0,
        n_time: int | None = None,
        static_response: int | None = None,
        max_tokens: int | None = None,
        **kwargs,
    ) -> list[Prepared]:
        """Prepare one interval of a recording.

        For a grid pass [channels, samples] with fs in Hz or an ordered collection
        of GroupSignal objects. For behavior pass a 1D series with variable and
        either fs or timestamps. For fMRI pass stats and tr_s, adding frames for
        dynamic inputs. Large channel sets split into multiple row blocks.
        """
        entry = self.entry(key)
        grid_args = (groups, group, channel_names, valid, rate_hz, static_response, max_tokens)
        if key == "behavior/continuous":
            if any(arg is not None for arg in grid_args) or window_start_s != 0:
                raise PreprocessError(
                    "For behavior use start_sample and a single series with its native times"
                )
            if "variable" not in kwargs:
                raise PreprocessError("Specify variable, for example variable='running_speed'")
            return [
                prepare_behavior(
                    entry,
                    kwargs.pop("variable"),
                    data,
                    fs=fs,
                    unit=unit or "au",
                    n_time=n_time,
                    **kwargs,
                )
            ]
        if entry.layout == "volume_4d":
            if (
                any(arg is not None for arg in (*grid_args, fs, unit, n_time))
                or window_start_s != 0
            ):
                raise PreprocessError("For fMRI use stats, tr_s and optional frames")
            if data is not None:
                if "frames" in kwargs:
                    raise PreprocessError("Provide frames only once")
                kwargs["frames"] = data
            return [prepare_volume(entry, **kwargs)]
        if groups is None:
            if data is None or fs is None:
                raise PreprocessError("Provide data and fs, or use groups")
            name = group if group is not None else next(iter(entry.accepts_groups))
            groups = [
                GroupSignal(
                    name, data, fs, unit=unit, channel_names=channel_names, valid=valid, **kwargs
                )
            ]
        elif kwargs or any(
            arg is not None for arg in (data, fs, group, unit, channel_names, valid)
        ):
            raise PreprocessError("Give each sensor group's data, rate and unit on its GroupSignal")
        return prepare_grid(
            entry,
            groups,
            rate_hz=rate_hz,
            window_start_s=window_start_s,
            n_time=n_time,
            static_response=static_response,
            max_tokens=max_tokens,
        )

    @torch.no_grad()
    def encode(self, prepared: Sequence[Prepared] | Prepared) -> list[Encoded]:
        """Encode windows independently so that each keeps its native sequence length."""
        windows = _batch(prepared, Prepared)
        entry = self.entry(windows[0].entry)
        shape = (entry.in_channels, *entry.canvas)
        result = []
        with strict_fp32():
            for window in windows:
                if window.input.shape != shape or window.mask.shape != shape:
                    raise ValueError(f"{entry.key} expects input and mask of shape {shape}")
                if window.input.dtype != np.float32 or window.mask.dtype != np.bool_:
                    raise TypeError("Expected a float32 input and a Boolean mask")
                x = torch.from_numpy(np.ascontiguousarray(window.input)).to(self.device)
                mask = torch.from_numpy(np.ascontiguousarray(window.mask)).to(self.device)
                ids, cells, coords, z = self.model.encode(entry, x, mask)
                result.append(
                    Encoded(entry.key, ids, cells, entry.token_grid, coords, z, self.sha256)
                )
        return result

    @staticmethod
    def _check_ids(ids: Tensor) -> None:
        if ids.ndim != 2 or ids.shape[1] != N_CODEBOOKS or not ids.shape[0]:
            raise ValueError(f"Expected nonempty token IDs of shape [N, {N_CODEBOOKS}]")
        if ids.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("Token IDs must be signed integers with at least 16 bits")
        if torch.any((ids < 0) | (ids >= CODEBOOK_SIZE)):
            raise ValueError(f"Token IDs must be in [0, {CODEBOOK_SIZE - 1}]")

    def _validate(self, entry: Entry, ids: Tensor, mask: Tensor) -> None:
        self._check_ids(ids)
        if mask.dtype != torch.bool or tuple(mask.shape) != (entry.max_tokens,):
            raise ValueError(f"Expected a flat Boolean token mask of length {entry.max_tokens}")
        if int(mask.sum()) != ids.shape[0]:
            raise ValueError("The number of observed patches must equal the number of ID rows")

    def from_ids(self, key: str, ids, token_mask, *, checkpoint_sha256: str) -> Encoded:
        """Restore an encoded window using its IDs, patch mask and checkpoint digest."""
        if checkpoint_sha256 != self.sha256:
            raise ValueError("These tokens belong to a different checkpoint")
        entry = self.entry(key)
        ids = torch.as_tensor(ids, device=self.device)
        cells = torch.as_tensor(token_mask, device=self.device)
        self._validate(entry, ids, cells)
        return Encoded(
            key, ids.long(), cells, entry.token_grid, coordinates(entry, cells), None, self.sha256
        )

    def _check_item(self, entry: Entry, item: Encoded) -> None:
        if item.checkpoint_sha256 != self.sha256 or item.grid != entry.token_grid:
            raise ValueError("Incompatible token grid or checkpoint")
        self._validate(entry, item.ids, item.token_mask)

    def _features(self, items: list[Encoded], post_only: bool) -> list[Tensor]:
        entry = self.entry(items[0].entry)
        for item in items:
            self._check_item(entry, item)
        ids = torch.cat([x.ids.to(self.device, dtype=torch.long) for x in items])
        cells = torch.stack([x.token_mask.to(self.device) for x in items])
        counts = [x.n_tokens for x in items]
        x = self.model.features(entry, ids, cells, counts, post_only=post_only)
        return list(x.split(counts))

    @torch.no_grad()
    def decoder_features(
        self,
        encoded: Sequence[Encoded] | Encoded,
        *,
        stage: Literal["decoder", "post"] = "decoder",
    ) -> list[Tensor]:
        """Return [N, 1024] features at the decoder output or its input (stage='post')."""
        if stage not in ("decoder", "post"):
            raise ValueError("Choose stage='decoder' or stage='post'")
        with strict_fp32():
            return self._features(_batch(encoded, Encoded), stage == "post")

    def cell_mask(self, encoded: Encoded) -> np.ndarray:
        """Expand all occupied patches to an observation mask at sample resolution."""
        entry = self.entry(encoded.entry)
        self._check_item(entry, encoded)
        cells = encoded.token_mask.reshape(*encoded.grid).cpu().numpy()
        for axis, width in enumerate(entry.patch):
            cells = np.repeat(cells, width, axis=axis)
        return np.broadcast_to(cells, (entry.in_channels, *entry.canvas)).copy()

    @torch.no_grad()
    def decode(
        self, encoded: Sequence[Encoded] | Encoded, masks=None, *, tiled: bool = False
    ) -> list[np.ndarray]:
        """Reconstruct normalized arrays, setting masked samples to zero.

        Supply the original Prepared windows or their Boolean masks to retain
        missing values and padding. By default each occupied patch is filled.
        Set tiled=True to lower peak memory in the last convolutional stages.
        Small floating-point differences in the reconstructed values are possible.
        """
        items = _batch(encoded, Encoded)
        entry = self.entry(items[0].entry)
        if masks is None:
            masks = [self.cell_mask(item) for item in items]
        elif isinstance(masks, (Prepared, np.ndarray, Tensor)):
            masks = [masks]
        else:
            masks = list(masks)
        if len(masks) != len(items):
            raise ValueError("Provide one observation mask per encoded window")
        checked = []
        for item, mask in zip(items, masks, strict=True):
            if isinstance(mask, Prepared):
                if mask.entry != entry.key:
                    raise ValueError("Mask and encoded window refer to different input types")
                mask = mask.mask
            mask = torch.as_tensor(mask, device=self.device)
            shape = (entry.in_channels, *entry.canvas)
            if mask.dtype != torch.bool or tuple(mask.shape) != shape:
                raise ValueError(f"Expected a Boolean observation mask with shape {shape}")
            cells = item.token_mask.to(self.device)
            if cells.dtype != torch.bool or cells.shape != (entry.max_tokens,):
                raise ValueError("Invalid token mask")
            if (patch_mask(entry, mask) & ~cells).any():
                raise ValueError("Observation mask includes patches without token IDs")
            checked.append(mask)
        outputs = []
        with strict_fp32():
            features = self._features(items, False)
            for item, x, mask in zip(items, features, checked, strict=True):
                y = self.model.reconstruct(
                    entry, x, item.token_mask.to(self.device), mask, tiled=tiled
                )
                outputs.append(y.cpu().numpy())
        return outputs

    @torch.no_grad()
    def codebook_vectors(self, ids: Tensor) -> Tensor:
        """Look up the concatenated [N, 64] code vectors for a matrix of IDs."""
        self._check_ids(ids)
        with strict_fp32():
            return self.model.quantizer.decode(ids.to(self.device, dtype=torch.long))

    @torch.no_grad()
    def codebooks(self) -> Tensor:
        """Return the eight normalized codebooks, shaped [8, 4096, 8]."""
        with strict_fp32():
            return torch.stack([book.vectors for book in self.model.quantizer.codebooks])
