"""Verify preprocessing and token IDs using synthetic inputs.

    python -m brainmu_tokenizer_v2.selftest --weights <package>/weights [--device cuda]

Compare each route's float32 input canvas and token IDs to the supplied reference.
Preprocessing should reproduce the reference canvas exactly. Token IDs may differ
with device and library versions, so the test reports their agreement fraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "_selftest_data"

#: route -> (entry, how the invented input is read)
CASES = {
    "human": "human/eeg",
    "monkey": "monkey/spike",
    "mouse": "mouse/calcium",
    "behavior": "behavior/continuous",
}


def invented_inputs(seed: int = 20261020) -> dict:
    """The invented signals (also stored in inputs.npz, which is what the test reads)."""
    rng = np.random.default_rng(seed)
    t = np.arange(250 * 20) / 250.0
    eeg = (rng.standard_normal((21, t.size)) * 15e-6 + 10e-6 * np.sin(2 * np.pi * 9.5 * t)).astype(np.float32)
    spikes = rng.poisson(0.4, size=(40, 800)).astype(np.float32)               # 40 units, 20 ms bins
    dff = (rng.standard_normal((24, 600)) * 0.05 + 0.1).astype(np.float32)     # 24 cells, 30 Hz
    events = np.clip(rng.standard_normal((24, 600)) - 1.5, 0, None).astype(np.float32)
    speed = (np.cumsum(rng.standard_normal(9000)) * 0.1 + 5).astype(np.float32)  # 60 Hz
    return dict(eeg=eeg, spikes=spikes, dff=dff, events=events, speed=speed)


def prepare(tok, route, x):
    import brainmu_tokenizer_v2 as bt
    if route == "human":
        return tok.prepare("human/eeg", x["eeg"], fs=250.0)[0]
    if route == "monkey":
        return tok.prepare("monkey/spike", x["spikes"], fs=50.0, group="spike_count", bin_size_s=0.02)[0]
    if route == "mouse":
        names = [f"roi{i:02d}" for i in range(x["dff"].shape[0])]
        groups = [bt.GroupSignal("dff", x["dff"], 30.0, channel_names=names),
                  bt.GroupSignal("event", x["events"], 30.0, channel_names=names)]
        return tok.prepare("mouse/calcium", groups=groups)[0]
    return tok.prepare("behavior/continuous", x["speed"], fs=60.0, variable="running_speed", unit="cm/s")[0]


def canvas_sha(obs) -> str:
    h = hashlib.sha256(np.ascontiguousarray(obs.input).tobytes())
    h.update(np.ascontiguousarray(obs.mask).tobytes())
    return h.hexdigest()


def run(weights: Path, *, device: str = "cuda", routes=None, write_reference: Path | None = None) -> dict:
    import brainmu_tokenizer_v2 as bt
    with np.load(HERE / "inputs.npz") as f:
        x = {k: f[k] for k in f.files}
    reference = {} if write_reference else json.loads((HERE / "reference.json").read_text())
    report = {}
    for route in routes or CASES:
        tok = bt.load(weights / route, device=device)
        obs = prepare(tok, route, x)
        [enc] = tok.encode([obs])
        ids = enc.ids.cpu().numpy()
        if write_reference:
            reference[route] = dict(entry=CASES[route], asset_sha256=tok.sha256, canvas_sha256=canvas_sha(obs),
                                    ids=ids.tolist())
            continue
        ref = reference[route]
        ref_ids = np.asarray(ref["ids"])
        same_shape = ref_ids.shape == ids.shape
        report[route] = dict(entry=CASES[route], asset_sha256_matches=tok.sha256 == ref["asset_sha256"],
                             canvas_identical=canvas_sha(obs) == ref["canvas_sha256"], n_tokens=int(ids.shape[0]),
                             id_agreement=float((ids == ref_ids).mean()) if same_shape else 0.0)
        del tok
    if write_reference:
        write_reference.write_text(json.dumps(reference))
        return reference
    return report


def write_inputs(path: Path = HERE / "inputs.npz") -> Path:
    """Build-time only: store the invented signals the test reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **invented_inputs())
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="brainmu_tokenizer_v2 installation self-test")
    ap.add_argument("--weights", type=Path, required=True, help="directory holding human/ monkey/ mouse/ behavior/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--routes", nargs="*", default=None)
    ap.add_argument("--write-reference", type=Path, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    report = run(a.weights, device=a.device, routes=a.routes, write_reference=a.write_reference)
    print(json.dumps(report, indent=1) if not a.write_reference else f"reference written: {a.write_reference}")
    if not a.write_reference:
        ok = all(r["asset_sha256_matches"] and r["canvas_identical"] for r in report.values())
        print("canvases identical:", ok, "| id agreement:", {k: round(v["id_agreement"], 6) for k, v in report.items()})
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
