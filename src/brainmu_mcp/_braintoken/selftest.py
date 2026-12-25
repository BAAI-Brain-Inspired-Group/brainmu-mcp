"""Check a BrainToken installation against synthetic reference signals.

Run one checkpoint with ``python -m braintoken.selftest human``. Use ``all``
to check all four checkpoints. The optional --all-inputs flag also exercises
every input type with a separate round trip.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.resources import files

import numpy as np
import torch

from .api import Tokenizer
from .loading import load
from .preprocess import GroupSignal, Prepared, volume_statistics
from .registry import CHECKPOINTS


def reference_inputs() -> dict[str, dict]:
    """Generate the fixed signals used to compute the packaged reference IDs."""
    rng = np.random.default_rng(20261020)
    times = np.arange(5000) / 250
    eeg = rng.standard_normal((21, times.size)) * 15e-6 + 10e-6 * np.sin(2 * np.pi * 9.5 * times)
    spikes = rng.poisson(0.4, size=(40, 800))
    dff = rng.standard_normal((24, 600)) * 0.05 + 0.1
    events = np.maximum(rng.standard_normal((24, 600)) - 1.5, 0)
    speed = np.cumsum(rng.standard_normal(9000)) * 0.1 + 5
    return {
        "human/eeg": dict(data=eeg.astype(np.float32), fs=250),
        "monkey/spike": dict(
            data=spikes.astype(np.float32), fs=50, group="spike_count", bin_size_s=0.02
        ),
        "mouse/calcium": dict(
            groups=[
                GroupSignal("dff", dff.astype(np.float32), 30),
                GroupSignal("event", events.astype(np.float32), 30),
            ]
        ),
        "behavior/continuous": dict(
            data=speed.astype(np.float32), fs=60, variable="running_speed", unit="cm/s"
        ),
    }


def _extra_inputs(key: str) -> dict:
    """Small numerical fixtures for the remaining modalities."""
    rng = np.random.default_rng(42)
    species, modality = key.split("/")
    if modality in {"eeg", "ieeg"}:
        rows = 1 if species == "mouse" else 8
        values = rng.normal(0, 10e-6, (rows, 256))
        values[:, 24:32] = np.nan
        return dict(data=values, fs=256, n_time=256)
    if modality == "meg":
        positions = [f"site{i}" for i in range(8)]
        return dict(
            groups=[
                GroupSignal("mag", rng.normal(0, 1e-13, (8, 400)), 800, positions=positions),
                GroupSignal(
                    "grad_planar",
                    rng.normal(0, 1e-11, (16, 400)),
                    800,
                    positions=positions * 2,
                    slots=[1] * 8 + [2] * 8,
                ),
            ],
            n_time=400,
        )
    if modality == "fnirs":
        return dict(
            groups=[GroupSignal(g, rng.normal(0, 1e-6, (8, 80)), 10) for g in ("hbo", "hbr")],
            n_time=80,
        )
    if modality == "spike":
        return dict(data=rng.poisson(0.2, (32, 100)), fs=50, bin_size_s=0.02, n_time=100)
    if modality == "calcium":
        return dict(data=rng.exponential(0.05, (32, 60)), fs=20, group="event", n_time=60)
    if modality.startswith("fmri_"):
        run = rng.normal(100, 1, (8, 40, 40, 40)).astype(np.float32)
        mask = np.square(np.indices(run.shape[1:]) - 19.5).sum(0) < 16**2
        frames = run[:2] if modality == "fmri_dynamic" else None
        return dict(stats=volume_statistics(run, mask), tr_s=1.5, frames=frames)
    raise ValueError(f"No synthetic case for {key}")


def _canvas_hash(window: Prepared) -> str:
    digest = hashlib.sha256(window.input.astype("<f4", copy=False).tobytes())
    digest.update(window.mask.tobytes())
    return digest.hexdigest()


def _check(tokenizer: Tokenizer, *, all_inputs: bool, exact: bool) -> None:
    reference = reference_inputs()
    name = tokenizer.species
    for key in tokenizer.entries:
        if key not in reference and not all_inputs:
            continue
        args = reference[key] if key in reference else _extra_inputs(key)
        [window] = tokenizer.prepare(key, **args)
        [tokens] = tokenizer.encode(window)
        message = f"{key}  {tokens.n_tokens:,} tokens"
        if key in reference:
            path = files(__package__).joinpath("configs", "reference.npz")
            with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
                if _canvas_hash(window) != str(data[name + "_canvas"]):
                    raise RuntimeError(f"{key} preprocessing differs from the reference")
                expected = data[name + "_ids"]
            ids = tokens.ids.cpu().numpy()
            if expected.shape != ids.shape:
                raise RuntimeError(f"Unexpected ID shape {ids.shape} for {key}")
            matches = int((expected == ids).sum())
            message += f"  {matches:,}/{ids.size:,} reference IDs match"
            if matches != ids.size:
                if exact or matches == 0:
                    raise RuntimeError(message)
                message += "  (check numerical precision and library versions)"
        restored = tokenizer.from_ids(
            key,
            tokens.ids.to(torch.int16),
            tokens.token_mask,
            checkpoint_sha256=tokens.checkpoint_sha256,
        )
        if not torch.equal(restored.coordinates, tokens.coordinates):
            raise RuntimeError(f"Failed to restore the token grid for {key}")
        [output] = tokenizer.decode(restored, masks=window, tiled=True)
        if (
            output.shape != window.input.shape
            or not np.isfinite(output).all()
            or output[~window.mask].any()
        ):
            raise RuntimeError(f"Invalid reconstruction for {key}")
        print(message + "  ·  reconstruction checked", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=[*CHECKPOINTS, "all"])
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA device")
    parser.add_argument("--all-inputs", action="store_true", help="Exercise every supported input")
    parser.add_argument(
        "--exact", action="store_true", help="Fail on any difference in reference IDs"
    )
    args = parser.parse_args()
    names = CHECKPOINTS if args.checkpoint == "all" else [args.checkpoint]
    for name in names:
        _check(load(name, device=args.device), all_inputs=args.all_inputs, exact=args.exact)


if __name__ == "__main__":
    main()
