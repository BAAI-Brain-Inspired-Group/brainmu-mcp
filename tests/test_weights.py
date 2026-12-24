"""Verify one route at a time with a local Hub substitute and the real checkpoint reader."""
import hashlib
import json
from unittest.mock import Mock, call

import huggingface_hub
import pytest
from brainmu_tokenizer_v2 import checkpoints

from brainmu_mcp import config
from brainmu_mcp.braintoken import runtime

MODEL = b"tiny test weights"
DIGEST = hashlib.sha256(MODEL).hexdigest()


def public_config(route, monkeypatch):
    data = {"tokenizer": route, "weights": {"sha256": DIGEST}}
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setitem(checkpoints._CONFIG_SHA256, route, hashlib.sha256(canonical).hexdigest())
    return json.dumps(data).encode()


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINMU_DEVICE", "cpu")
    monkeypatch.setenv("BRAINMU_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("BRAINMU_MCP_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setattr(runtime.bt, "load", lambda *a, **kw: pytest.fail("unexpected model allocation"))

    def download(repo, filename, *, revision, local_dir, token):
        files = {"config.json": public_config("mouse", monkeypatch), "model.safetensors": MODEL}
        local_dir.mkdir(parents=True, exist_ok=True)
        destination = local_dir / filename
        destination.write_bytes(files[filename])
        return str(destination)

    hub = Mock(side_effect=download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)
    return runtime.ModelRuntime(), hub, tmp_path / "mouse"


def test_fetch_does_not_hold_inference_lock(weights):
    from concurrent.futures import ThreadPoolExecutor

    manager, _, _ = weights
    with ThreadPoolExecutor(max_workers=1) as pool:
        with manager.lock:
            assert pool.submit(manager.download_weights, "mouse").result(timeout=5)["verified"]


def test_selected_files_only_and_verified_local_reuse(weights):
    manager, hub, path = weights
    repo = "baai-brain/braintoken-1221-mouse"
    before = manager.status()["routes"]["mouse"]
    assert before["repository"] == repo and before["download_bytes"] > 0
    assert not before["present"]
    hub.assert_not_called()
    result = manager.download_weights("mouse")
    assert result["route"] == "mouse" and result["path"] == str(path)
    assert result["verified"] and not result["reused"]
    assert result["sha256"] == DIGEST and result["size_bytes"] == len(MODEL)
    assert list(path.parent.iterdir()) == [path]
    info = manager.status()["routes"]["mouse"]
    assert info["present"] and not info["loaded"]
    assert manager.download_weights("mouse") == {**result, "reused": True}
    assert hub.call_args_list == [
        call(repo, name, revision=runtime.RELEASES["mouse"][0], local_dir=path, token=False)
        for name in ("config.json", "model.safetensors")
    ]


def test_resume_only_missing_file_after_interruption(weights, monkeypatch):
    manager, hub, path = weights
    path.mkdir()
    config_path = path / "config.json"
    original = public_config("mouse", monkeypatch)
    config_path.write_bytes(original)
    download = hub.side_effect
    hub.side_effect = OSError("private upstream detail")
    with pytest.raises(ValueError, match="model.safetensors") as exc:
        manager.download_weights("mouse")
    assert "private upstream detail" not in str(exc.value)
    hub.side_effect = download
    assert manager.download_weights("mouse")["verified"]
    assert [request.args[1] for request in hub.call_args_list] == ["model.safetensors"] * 2
    assert config_path.read_bytes() == original


@pytest.mark.parametrize(("bad", "message"), [
    ("modified", "1221"),
    ("wrong route", "configuration|found human"),
    ("corrupt weights", "SHA-256"),
    ("mixed formats", "Mixed"),
])
def test_preserve_unusable_local_files_without_download(weights, monkeypatch, bad, message):
    manager, hub, path = weights
    path.mkdir()
    data = public_config("human" if bad == "wrong route" else "mouse", monkeypatch)
    (path / "config.json").write_bytes(b"{}" if bad == "modified" else data)
    if bad == "corrupt weights":
        (path / "model.safetensors").write_bytes(b"truncated")
    if bad == "mixed formats":
        (path / "ema.safetensors").write_bytes(MODEL)
    original = {file: file.read_bytes() for file in path.iterdir()}
    with pytest.raises(ValueError, match=message):
        manager.download_weights("mouse")
    hub.assert_not_called()
    assert {file: file.read_bytes() for file in path.iterdir()} == original


def test_existing_model_is_checked_against_fetched_config(weights):
    manager, hub, path = weights
    path.mkdir()
    model = path / "model.safetensors"
    model.write_bytes(b"unrelated model")
    with pytest.raises(ValueError, match="SHA-256"):
        manager.download_weights("mouse")
    assert [request.args[1] for request in hub.call_args_list] == ["config.json"]
    assert model.read_bytes() == b"unrelated model"


def test_existing_formal_weights_are_verified_offline(weights):
    manager, hub, path = weights
    path.mkdir()
    (path / "COMPLETE.json").write_text(json.dumps({"sha256": DIGEST}))
    (path / "encoding_spec.json").write_text(json.dumps({"species": "mouse", "weight_state": "ema"}))
    model = path / "ema.safetensors"
    model.write_bytes(MODEL)
    result = manager.download_weights("mouse")
    assert result["format"] == "formal" and result["verified"] and result["reused"]
    model.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        manager.download_weights("mouse")
    assert model.read_bytes() == b"damaged"
    hub.assert_not_called()


def test_unknown_route_and_incomplete_symlink_do_not_write(weights):
    manager, hub, path = weights
    elsewhere = path.parent / "elsewhere"
    elsewhere.mkdir()
    path.symlink_to(elsewhere, target_is_directory=True)
    for route in ("../elsewhere", "mouse"):
        with pytest.raises(ValueError):
            manager.download_weights(route)
    hub.assert_not_called()
    assert not list(elsewhere.iterdir())


def test_default_cache_existing_checkout_and_overrides(tmp_path, monkeypatch):
    for name in ("BRAINMU_WEIGHTS_DIR", "BRAINTOKEN_WEIGHTS", "BRAINMU_MCP_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    monkeypatch.setattr(config, "PACKAGE_ROOT", project)
    cfg = project / "assets.toml"
    cache = tmp_path / ".cache/braintoken/weights"
    assert config.RuntimeConfig.load(cfg).weights_dir == cache
    assert not cache.exists()
    local = project / "assets/weights"
    local.mkdir(parents=True)
    assert config.RuntimeConfig.load(cfg).weights_dir == local
    cfg.write_text('[assets]\nweights_dir = "custom"\n')
    assert config.RuntimeConfig.load(cfg).weights_dir == project / "custom"
    monkeypatch.setenv("BRAINTOKEN_WEIGHTS", "~/shared")
    assert config.RuntimeConfig.load(cfg).weights_dir == tmp_path / "shared"


def test_hub_failure_does_not_echo_signed_urls_or_promise_resume(weights):
    manager, hub, _ = weights
    hub.side_effect = TimeoutError("https://example.invalid/download?token=private")
    with pytest.raises(ValueError, match="may restart from zero") as exc:
        manager.download_weights("mouse")
    assert "private" not in str(exc.value)
