from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

import mcp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = str(ROOT / ".venv" / "bin" / "brainmu-mcp")


def _parse_tool_text(result) -> dict:
    for block in result.content:
        if hasattr(block, "text"):
            return json.loads(block.text)
    raise AssertionError(f"No text content block in {result}")


async def main() -> None:
    params = mcp.StdioServerParameters(
        command=SERVER_BIN,
        args=["--transport", "stdio"],
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "BRAINMU_MAX_RESIDENT_ROUTES": "1",  # keep host RSS bounded during 4-route sweep
        },
    )

    with tempfile.TemporaryDirectory(prefix="brainmu_mcp_test_") as tmp:
        tmp_dir = Path(tmp)

        async with mcp.Client(params, read_timeout_seconds=600) as client:
            tools_res = await client.list_tools()
            tool_names = sorted(t.name for t in tools_res.tools)
            print("Discovered MCP tools:", tool_names)
            assert {"align_to_neural_windows", "select_neural_tokens", "inspect_brainrosetta_dataset",
                    "import_brainrosetta_session", "reconstruct_fmri", "compare_neural_representations",
                    "search_brainrosetta_datasets"} <= set(tool_names)

            res_list = await client.list_resources()
            print("Discovered MCP resources:", [str(r.uri) for r in res_list.resources])

            # 1. Contract query
            c_res = _parse_tool_text(await client.call_tool("get_model_contracts", {"entry": "monkey/calcium"}))
            assert "event" in c_res["entry_contract"]["accepted_groups_and_units"]
            print("Contract check monkey/calcium: OK")

            # 2. Negative validation check: uV passed as V, and monkey/calcium dF/F rejection
            bad_eeg_npz = tmp_dir / "bad_uv_eeg.npz"
            rng = np.random.default_rng(0)
            np.savez(bad_eeg_npz, data=(rng.standard_normal((8, 1000)) * 120.0).astype(np.float32), fs=250.0, unit="V")
            v_bad = _parse_tool_text(await client.call_tool("validate_prepared_input", {"npz_path": str(bad_eeg_npz), "entry": "human/eeg"}))
            assert v_bad["status"] == "error" and any("microvolts" in e for e in v_bad["errors"]), v_bad
            print("Validator caught uV-as-V error cleanly:", v_bad["errors"][0][:90] + "...")

            bad_mcal_npz = tmp_dir / "bad_mcal.npz"
            np.savez(bad_mcal_npz, data=rng.standard_normal((16, 60)).astype(np.float32), fs=10.0, group="dff")
            v_mcal = _parse_tool_text(await client.call_tool("validate_prepared_input", {"npz_path": str(bad_mcal_npz), "entry": "monkey/calcium"}))
            assert v_mcal["status"] == "error", v_mcal
            print("Validator caught monkey/calcium dff rejection cleanly.")

            # 3. Formal 4-route selftest + multi-group / multi-block / roundtrip QC
            st = _parse_tool_text(await client.call_tool("server_status", {"run_selftest": True}))
            print("Server status device:", st["device"])
            assert set(st["selftest"]) == {"human", "monkey", "mouse", "behavior"}, st["selftest"]
            for rname, sdata in st["selftest"].items():
                print(f"  selftest[{rname}]: canvas_identical={sdata['canvas_identical']}, id_agreement={sdata['id_agreement']}")
                assert sdata["asset_sha256_matches"] is True
                assert sdata["canvas_identical"] is True
                assert sdata["id_agreement"] >= 0.99

            # Three blocks per window force a batch boundary inside a window.
            meeg_npz = tmp_dir / "mouse_3ch_eeg.npz"
            t_ax = np.arange(2560) / 256.0
            sig = np.stack([2e-4 * np.sin(2 * np.pi * 8 * t_ax), 1.5e-4 * np.cos(2 * np.pi * 12 * t_ax)]).astype(np.float32)
            np.savez(meeg_npz, data=np.vstack([sig, sig.mean(axis=0)]), fs=256.0, unit="V", channel_names=["A", "B", "C"])
            reps = ["prequant", "encoder_features"]
            enc_m = _parse_tool_text(
                await client.call_tool(
                    "encode_neural",
                    {"npz_path": str(meeg_npz), "entry": "mouse/eeg", "output_dir": str(tmp_dir / "bundle_mouse_eeg"),
                     "window_s": 5.0, "representations": reps},
                )
            )
            assert enc_m["status"] == "ok" and enc_m["manifest"]["blocks_per_window"] == 3, enc_m
            strict = _parse_tool_text(await client.call_tool("encode_neural", {
                "npz_path": str(meeg_npz), "entry": "mouse/eeg", "output_dir": str(tmp_dir / "strict"),
                "window_s": 5.0, "batch_strict_repro": True, "representations": reps,
            }))
            normal_dir, strict_dir = Path(enc_m["bundle_dir"]), Path(strict["bundle_dir"])
            with np.load(normal_dir / "tokens_and_side.npz") as a, np.load(strict_dir / "tokens_and_side.npz") as b:
                assert a["block_token_offsets"].shape == (2, 4)
                np.testing.assert_array_equal(a["block_token_offsets"][:, 0], a["window_token_offsets"][:-1])
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name])
                raw = np.vstack([sig, sig.mean(axis=0)]).reshape(3, 2, -1).transpose(1, 0, 2).astype(float)
                np.testing.assert_array_equal(a["side_units"], [["V"] * 3])
                np.testing.assert_array_equal(a["window_row_valid"], np.ones((2, 1, 3), bool))
                np.testing.assert_allclose(a["window_side_summary"][:, :3], raw.mean(-1), atol=1e-11)
                np.testing.assert_allclose(a["window_side_summary"][:, 3:], np.log1p(raw.std(-1)), rtol=1e-6)
            vectors = np.load(normal_dir / "encoder_features_flat.npy")
            assert vectors.shape == (enc_m["manifest"]["total_tokens"], 1024)
            means = np.load(normal_dir / "window_encoder_mean.npy")
            np.testing.assert_array_equal(means, vectors.reshape(2, -1, 1024).mean(axis=1))
            for path in normal_dir.glob("*.npy"):
                np.testing.assert_array_equal(np.load(path), np.load(strict_dir / path.name))
            stream = tmp_dir / "samples.npz"
            np.savez(stream, timestamps_s=[100, 105, 110], values=[1, 2, 3])
            aligned = tmp_dir / "aligned.npz"
            result = _parse_tool_text(await client.call_tool("align_to_neural_windows", {
                "bundle_dir": str(normal_dir), "samples_npz_path": str(stream),
                "output_npz_path": str(aligned), "sync_points_s": [[100., 0.]],
            }))
            assert result["empty_windows"] == 0
            with np.load(aligned) as data:
                np.testing.assert_array_equal(data["targets"][:, 0], [1, 2])
            selected = tmp_dir / "tokens.npz"
            query = {"bundle_dir": str(normal_dir), "output_npz_path": str(selected),
                     "channels": ["C"], "time_range_s": [5., 5.125], "representation": ["prequant", "side_info"]}
            result = _parse_tool_text(await client.call_tool("select_neural_tokens", query))
            assert result["n_tokens"] == 4
            with np.load(selected) as data:
                np.testing.assert_array_equal(data["block_indices"], [2] * 4)
                np.testing.assert_array_equal(data["window_indices"], [1] * 4)
                np.testing.assert_array_equal(data["source_window_indices"], [1])
                np.testing.assert_array_equal(data["window_row_valid"], [[[False, False, True]]])
                np.testing.assert_allclose(data["window_log_scale"][0, 0], [np.nan, np.nan, np.log1p(raw[1, 2].std())],
                                           rtol=1e-6)
                np.testing.assert_array_equal(data["prequant"], np.load(normal_dir / "prequant_flat.npy")[data["token_indices"]])
                indices = data["token_indices"]
            hidden = tmp_dir / "encoder.npz"
            await client.call_tool("select_neural_tokens", dict(query, representation="encoder_features",
                                                                output_npz_path=str(hidden)))
            with np.load(hidden) as data:
                np.testing.assert_array_equal(data["token_indices"], indices)
                np.testing.assert_array_equal(data["encoder_features"], vectors[indices])
            err = await client.call_tool("select_neural_tokens", dict(query, channels=["absent"]))
            assert err.is_error and "absent" in err.content[0].text
            retry = await client.call_tool(
                "encode_neural",
                {"npz_path": str(meeg_npz), "entry": "mouse/eeg", "output_dir": enc_m["bundle_dir"]},
            )
            assert retry.is_error and "new or empty" in retry.content[0].text, retry
            qc_m = _parse_tool_text(await client.call_tool("decode_and_qc", {
                "bundle_dir": str(normal_dir), "max_eval_windows": 1, "save_reconstructed_physical": True,
            }))
            assert qc_m["qc_metrics"]["evaluated_windows"] == [0]
            assert not qc_m["all_windows_decoded"] and qc_m["total_windows"] == 2
            assert "max_eval_windows=2" in qc_m["warnings"][0]
            with np.load(qc_m["reconstructed_physical_npz"]) as recon:
                assert recon["total_windows"] == 2
                np.testing.assert_array_equal(recon["window_times_s"], [[0., 5.]])
                assert recon["window_0"].shape[1] == 3
            assert qc_m["qc_metrics"]["normalized_domain"]["pearson_r"] > 0.99, qc_m
            print("Multi-block mouse/eeg encode + decode_and_qc r =", qc_m["qc_metrics"]["normalized_domain"]["pearson_r"])

            print("ALL MCP PROTOCOL & 4-ROUTE PARITY CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
