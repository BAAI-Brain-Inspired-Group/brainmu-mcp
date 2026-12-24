"""Check event alignment over stdio. Pass --eeg to test the BrainToken EEG sample."""

import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from _client import call, session


async def check_events(client, work):
    trials, keys, out = work / "trials.npz", work / "keys.npz", work / "matched.npz"
    np.savez(trials, trial_id=["t1", "t2", "t3"], stimulus_id=["A", "B", "A"], onset_s=[0., 1., 3.])
    # The key clock leads by 10 s. Two keys coincide and the last falls on an excluded edge.
    np.savez(keys, timestamps_s=[10.2, 11., 11., 12.], event_id=[1, 2, 3, 4], values=["L", "L", "R", "R"])
    report = await call(client, "align_to_neural_windows", trials_npz_path=str(trials), trial_window_s=[0, 1],
                        samples_npz_path=str(keys), sync_points_s=[[10, 0]], output_npz_path=str(out))
    with np.load(out) as z:
        np.testing.assert_array_equal(z["stimulus_id"], ["A", "B", "A"])
        np.testing.assert_array_equal(z["sample_counts"], [1, 2, 0])
        np.testing.assert_array_equal(z["sample_ranges"], [[0, 1], [1, 3], [4, 4]])
        lo, hi = z["sample_ranges"][1]
        np.testing.assert_array_equal(z["event_values"][lo:hi], ["L", "R"])
        np.testing.assert_equal(report["unmatched_events"], 1)
        print(f"Key counts per trial {z['sample_counts'].tolist()}. One key fell outside all trials.")


async def check_eeg(client, work, source, output):
    with np.load(source) as z:
        signal, channels, fs, cue = z["eeg"], z["channels"], float(z["fs"]), float(z["cue_s"])
    np.testing.assert_equal((signal.shape, fs, cue), ((64, 1328), 160., 4.2))
    prepared, bundle = work / "eeg.npz", work / "bundle"
    np.savez(prepared, data=signal, fs=fs, unit="V", channel_names=channels)
    await call(client, "encode_neural", entry="human/eeg", npz_path=str(prepared), output_dir=str(bundle),
               representations=["encoder_features", "prequant", "decoder_features"])
    info = await call(client, "inspect_neural_bundle", bundle_dir=str(bundle))
    np.testing.assert_equal(sorted(info["token_representations"]),
                            sorted(["ids", "codevec", "encoder_features", "prequant", "decoder_features"]))
    # In the BrainToken EEG notebook each patch covers eight channels and eight samples.
    with np.load(bundle / "tokens_and_side.npz") as z:
        ids = z["ids_flat"]
        np.testing.assert_equal(ids.shape, (1328, 8))
        np.testing.assert_array_equal(ids[0], [2326, 2546, 74, 2262, 3316, 1177, 641, 3610])
        print(f"{len(ids)} EEG tokens. All eight IDs of the first token match the BrainToken example.")

    trials = work / "cue.npz"
    np.savez(trials, trial_id=["S001R03-1"], stimulus_id=["right_fist"], onset_s=[cue])
    # The cue starts at time bin 84 (50 ms per bin). C3 belongs to channel block 1.
    rows = 166 + np.arange(84, 94)
    selected = output or work / "c3.npz"
    widths = {"ids": 8, "encoder_features": 1024, "prequant": 64, "codevec": 64, "decoder_features": 1024}
    await call(client, "select_neural_tokens", bundle_dir=str(bundle), trials_npz_path=str(trials),
               trial_window_s=[0, .5], time_mode="contained", channels=["C3"],
               representation=list(widths), output_npz_path=str(selected.resolve()))
    with np.load(selected) as z:
        np.testing.assert_array_equal(z["token_indices"], rows)
        np.testing.assert_array_equal(z["coordinates"], [[1, i] for i in range(84, 94)])
        np.testing.assert_array_equal(z["stimulus_id"], ["right_fist"])
        np.testing.assert_array_equal(z["ids"], ids[rows])
        for name, width in widths.items():
            np.testing.assert_equal(z[name].shape, (10, width))
            if name != "ids":
                full = np.load(bundle / f"{name}_flat.npy", mmap_mode="r")
                np.testing.assert_array_equal(z[name], full[rows])
            print(f"{name} {z[name].shape}")
    print("All five representations cover the same 10 tokens in the C3 group in [4.2, 4.7) s.")
    if output:
        print(f"Saved selected tokens in {output}.")


def compare_braintoken(work, weights, device):
    """Run BrainToken on the same device after MCP exits to keep only one model resident."""
    import braintoken as bt

    tokenizer = bt.load(Path(weights) / "human", device=device)
    with np.load(work / "eeg.npz") as z:
        [window] = tokenizer.prepare("human/eeg", z["data"], fs=float(z["fs"]),
                                     channel_names=z["channel_names"].tolist(), n_time=z["data"].shape[1])
    # BrainToken 1221 passes the final encoder state into quant_proj after removing the class token.
    encoder = []
    hook = tokenizer.model.quant_proj.register_forward_pre_hook(lambda _, args: encoder.append(args[0]))
    try:
        [reference] = tokenizer.encode(window)
    finally:
        hook.remove()
    [hidden] = encoder
    with np.load(work / "bundle/tokens_and_side.npz") as z:
        np.testing.assert_array_equal(z["ids_flat"], reference.ids.cpu().numpy())
        np.testing.assert_array_equal(z["coordinates_flat"], reference.coordinates.cpu().numpy())
    features = {
        "encoder_features": hidden,
        "prequant": reference.prequant,
        "codevec": tokenizer.codebook_vectors(reference.ids),
        "decoder_features": tokenizer.decoder_features(reference)[0],
    }
    for name, tensor in features.items():
        saved = np.load(work / f"bundle/{name}_flat.npy")
        np.testing.assert_allclose(saved, tensor.detach().cpu().numpy(), atol=1e-6, rtol=1e-5, err_msg=name)
    print("IDs and coordinates match BrainToken. All four continuous representations agree within tolerance.")


async def main(eeg, compare, output):
    with TemporaryDirectory() as tmp:
        async with session() as client:
            await check_events(client, Path(tmp))
            if eeg:
                await check_eeg(client, Path(tmp), eeg, output)
            if compare:
                status = await call(client, "server_status")
        if compare:
            compare_braintoken(Path(tmp), status["weights_dir"], status["device"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg", type=Path, help="Path to examples/data/human_eeg.npz in the BrainToken repository")
    parser.add_argument("--compare", action="store_true", help="Also compare EEG outputs with the braintoken package")
    parser.add_argument("--output", type=Path, help="New NPZ file for the five representations of the selected EEG tokens")
    args = parser.parse_args()
    if args.output and (not args.eeg or args.output.suffix != ".npz" or args.output.exists()):
        parser.error("--output requires --eeg and a new .npz path")
    if args.compare and not args.eeg:
        parser.error("--compare requires --eeg")
    asyncio.run(main(args.eeg, args.compare, args.output))
