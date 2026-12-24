"""Exercise tools through the MCP SDK over stdio and in-memory transports."""
import asyncio
import json
import os
import sys
import threading

import numpy as np
import pytest
from mcp import Client, StdioServerParameters


def server(*options):
    return StdioServerParameters(
        command=sys.executable, args=["-B", "-m", "brainmu_mcp.server", *options],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "BRAINMU_DEVICE": "cpu"},
    )


def test_sync_tool_does_not_block_another_request(monkeypatch):
    from brainmu_mcp.server import mcp

    started, release = threading.Event(), threading.Event()

    def search(query, **kwargs):
        if query == "slow":
            started.set()
            assert release.wait(timeout=10)
        return {"datasets": [{"query": query}], "total": 1}

    monkeypatch.setattr("brainmu_mcp.brainrosetta.catalog.search_brainrosetta_datasets", search)

    async def check():
        async with Client(mcp) as client:
            name = "search_brainrosetta_datasets"
            slow = asyncio.create_task(client.call_tool(name, {"query": "slow"}))
            try:
                assert await asyncio.to_thread(started.wait, 10)
                fast = await client.call_tool(name, {"query": "fast"})
                assert fast.structured_content["datasets"] == [{"query": "fast"}]
                assert not slow.done()
            finally:
                release.set()
            assert (await slow).structured_content["datasets"] == [{"query": "slow"}]

    asyncio.run(check())


def test_tool_errors_hide_signed_urls(monkeypatch):
    from brainmu_mcp.server import mcp

    def search(query, **kwargs):
        url = "https://example.invalid/data?signature=private"
        if query == "payload":
            return {"status": "error", "errors": [f"Failed {url}"], "warnings": [url]}
        raise {"field": KeyError, "network": OSError}[query](url)

    monkeypatch.setattr("brainmu_mcp.brainrosetta.catalog.search_brainrosetta_datasets", search)

    async def check():
        async with Client(mcp) as client:
            for query in ("field", "network", "payload"):
                result = await client.call_tool("search_brainrosetta_datasets", {"query": query})
                assert result.is_error and "[URL omitted]" in result.content[0].text
                assert "private" not in result.model_dump_json()

    asyncio.run(check())


def test_validate_distinguishes_bad_archive_from_missing_fields(tmp_path):
    from brainmu_mcp.server import mcp

    path = tmp_path / "signal.npz"

    async def check():
        async with Client(mcp) as client:
            args = {"npz_path": str(path), "entry": "human/eeg"}
            path.write_text("invalid")
            failure = await client.call_tool("validate_prepared_input", args)
            assert failure.is_error and ".npz" in failure.content[0].text
            assert "pickle" not in failure.content[0].text
            np.savez(path, fs=128)
            diagnostic = await client.call_tool("validate_prepared_input", args)
            assert not diagnostic.is_error
            assert diagnostic.structured_content["status"] == "error"
            assert "data" in str(diagnostic.structured_content["errors"])

    asyncio.run(check())


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_structured_outputs_and_recoverable_error(tmp_path, mode):
    samples, trials, output = [tmp_path / name for name in ("samples.npz", "trials.npz", "out.npz")]
    np.savez(samples, timestamps_s=[0.2, 1.2], values=[1., 2.])
    np.savez(trials, trial_id=["a", "b"], onset_s=[0., 1.], duration_s=[1., 1.])
    args = dict(samples_npz_path=str(samples), trials_npz_path=str(trials), output_npz_path=str(output))

    async def check():
        async with Client(server(), mode=mode) as client:
            tools = (await client.list_tools()).tools
            assert {"align_to_neural_windows", "inspect_neural_bundle"} <= {t.name for t in tools}
            for tool in tools:
                assert "status" in tool.output_schema["required"], tool.name
                assert tool.annotations is not None
                assert tool.input_schema["additionalProperties"] is False
            rejected = await client.call_tool("align_to_neural_windows", dict(args, unknown_column="value"))
            assert rejected.is_error and "unknown_column" in rejected.content[0].text
            assert not output.exists()
            result = await client.call_tool("align_to_neural_windows", args)
            assert not result.is_error
            assert result.structured_content == json.loads(result.content[0].text)
            assert result.structured_content["output_npz_path"] == str(output)
            original = output.read_bytes()
            failure = await client.call_tool("align_to_neural_windows", args)
            assert failure.is_error
            assert output.read_bytes() == original
            assert not (await client.call_tool("get_model_contracts", {"entry": "human/eeg"})).is_error

    asyncio.run(check())


def test_read_only_intersects_allowlist(tmp_path):
    async def check():
        async with Client(server("--read-only", "--tools", "get_model_contracts", "align_to_neural_windows")) as client:
            tools = (await client.list_tools()).tools
            assert [t.name for t in tools] == ["get_model_contracts"]
            assert tools[0].annotations.read_only_hint
            result = await client.call_tool("align_to_neural_windows", {"output_npz_path": str(tmp_path / "out.npz")})
            assert result.is_error
            assert not (tmp_path / "out.npz").exists()

    asyncio.run(check())


def test_registration_preserves_tool_restrictions_and_remote_connections(tmp_path):
    from brainmu_mcp.clients import _upsert_claude_config, _upsert_codex_config

    launcher = tmp_path / "run_stdio.sh"
    claude, codex = tmp_path / "claude.json", tmp_path / "config.toml"
    args = ["--read-only", "--tools", "get_model_contracts"]
    old = "/previous/scripts/run_stdio.sh"
    claude.write_text(json.dumps({"mcpServers": {"brainmu": {"command": old, "args": args}}}))
    codex.write_text(f'[mcp_servers.brainmu]\ncommand = "{old}"\nargs = {json.dumps(args)}\ntool_timeout_sec = 42\n')
    for _ in range(2):
        assert _upsert_claude_config(claude, launcher)
        assert _upsert_codex_config(codex, launcher)
    assert json.loads(claude.read_text())["mcpServers"]["brainmu"]["args"] == args
    assert json.loads(claude.read_text())["mcpServers"]["brainmu"]["command"] == str(launcher)
    assert f'command = "{launcher}"' in codex.read_text()
    assert json.dumps(args) in codex.read_text()
    assert "tool_timeout_sec = 42" in codex.read_text()

    remote = "http://localhost:8765/mcp"
    claude.write_text(json.dumps({"mcpServers": {"brainmu": {"type": "http", "url": remote}}}))
    codex.write_text(f'[mcp_servers.brainmu]\nurl = "{remote}"\n')
    for path, upsert in ((claude, _upsert_claude_config), (codex, _upsert_codex_config)):
        original = path.read_bytes()
        assert upsert(path, launcher) is None
        assert original == path.read_bytes()


def test_default_and_opt_in_workflows():
    from brainmu_mcp import __version__

    async def names(*args):
        async with Client(server(*args)) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
            if "server_status" in tools:
                result = await client.call_tool("server_status", {})
                assert result.structured_content["server_version"] == __version__
                workflows = result.structured_content["optional_tools"]
                assert len(workflows) == 7
                assert all(item["enabled"] == (name in tools) and item["purpose"] for name, item in workflows.items())
            return tools

    async def check():
        core = await names()
        optional = {"assess_and_preprocess_signal", "run_standard_neuro_analysis",
                    "summarize_neural_bundle", "analyze_neural_probe", "analyze_latent_trajectories",
                    "interpret_task_representations", "encode_visual_siglip"}
        assert core.isdisjoint(optional)
        assert {"relate_neural_representations", "compare_neural_representations",
                "run_multivariable_decoding", "select_neural_tokens"} <= core
        assert await names("--all-tools") == core | optional
        assert await names("--tools", "analyze_neural_probe") == {"analyze_neural_probe"}

    asyncio.run(check())


@pytest.mark.parametrize("selection", [
    [], ["--all-tools"], ["--tools", "search_brainrosetta_datasets", "download_brainrosetta_dataset"],
])
def test_http_excludes_personal_account_even_with_all_tools(monkeypatch, selection):
    from brainmu_mcp import server as module

    removed = set()
    monkeypatch.setattr(module.mcp, "remove_tool", removed.add)
    monkeypatch.setattr(module.mcp, "streamable_http_app", lambda **kwargs: None)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    module.main(["--transport", "streamable-http", *selection])
    assert "download_brainrosetta_dataset" in removed
    assert "search_brainrosetta_datasets" not in removed


def test_read_only_exploration(tmp_path):
    from test_combinations import recorded

    recorded(tmp_path, False)

    async def check():
        async with Client(server("--read-only")) as client:
            inventory = await client.call_tool("inspect_neural_bundle", dict(bundle_dir=str(tmp_path), describe=True))
            assert "tokens_per_window" in inventory.structured_content["description"]
            result = await client.call_tool("relate_neural_representations", dict(
                source_path=str(tmp_path), representations=["ids", "codevec", "side_info"]))
            assert len(result.structured_content["pairs"]) == 3
            assert result.structured_content["n_observations"] == 16

    asyncio.run(check())
