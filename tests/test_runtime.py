"""Model discovery must not load model tensors or require all four routes."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from brainmu_mcp.braintoken.runtime import ModelRuntime
from brainmu_mcp.config import RuntimeConfig


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, BRAINMU_DEVICE="cpu", BRAINTOKEN_WEIGHTS=str(self.root), BRAINMU_WEIGHTS_DIR="")
        env.start()
        self.addCleanup(env.stop)

    def test_directory_precedence_and_missing_routes(self):
        rt = ModelRuntime()
        self.assertEqual(rt.config.weights_dir, self.root.resolve())
        os.environ["BRAINMU_WEIGHTS_DIR"] = str(self.root / "other")
        self.assertEqual(RuntimeConfig.load().weights_dir, self.root.resolve() / "other")
        self.assertEqual(rt.status(run_selftest=True)["selftest"], {})
        with self.assertRaisesRegex(ValueError, "human"):
            rt.status(run_selftest=True, selftest_routes=["human"])

    def test_public_route_and_cached_override(self):
        rt = ModelRuntime()
        path = self.root / "human"
        path.mkdir()
        (path / "model.safetensors").touch()
        with patch("brainmu_mcp.braintoken.runtime.checkpoints.public_checkpoint", return_value=("human", "digest")), \
             patch("brainmu_mcp.braintoken.runtime.checkpoints.load", return_value=SimpleNamespace(species="human")) as load:
            info = rt.available_routes()["human"]
            self.assertEqual((info["present"], info["format"], info["sha256"]), (True, "braintoken-1221", "digest"))
            load.assert_not_called()
            rt.get_tokenizer("human/eeg", route_override=str(path))
            with self.assertRaisesRegex(ValueError, "mouse"):
                rt.get_tokenizer("mouse/eeg", route_override=str(path))
            load.assert_called_once()

    def test_broken_config_does_not_hide_a_legacy_route(self):
        bad, good = self.root / "monkey", self.root / "mouse"
        bad.mkdir()
        good.mkdir()
        (bad / "config.json").write_text("{}")
        (good / "ema.safetensors").touch()
        (good / "COMPLETE.json").write_text(json.dumps({"sha256": "digest"}))
        (good / "encoding_spec.json").write_text(json.dumps({"species": "mouse", "weight_state": "ema"}))
        rt = ModelRuntime()
        info = rt.available_routes()
        self.assertFalse(info["monkey"]["present"])
        self.assertIn("1221", info["monkey"]["error"])
        self.assertEqual(info["mouse"]["format"], "formal")
        with self.assertRaisesRegex(ValueError, "found mouse"):
            rt.get_tokenizer("human", route_override=str(good))

    def test_explicit_vision_source_never_falls_back(self):
        rt = ModelRuntime()
        rt.config.siglip_gpu_dir = self.root / "gpu"
        rt.config.siglip_light_dir = self.root / "light"
        self.assertEqual(rt._siglip_source("auto"), (rt.config.siglip_fallback_hf, None))
        for key in ("large", "so400m"):
            with self.assertRaisesRegex(FileNotFoundError, "open_clip"):
                rt.get_siglip(key)
        with self.assertRaisesRegex(ValueError, "hf-hub"):
            rt.get_siglip("unknown")
        for path in (rt.config.siglip_gpu_dir, rt.config.siglip_light_dir):
            path.mkdir()
            for name in ("open_clip_config.json", "open_clip_model.safetensors"):
                (path / name).touch()
        self.assertEqual(rt._siglip_source("auto")[1], rt.config.siglip_light_dir)
        self.assertEqual(rt._siglip_source("so400m")[1], rt.config.siglip_gpu_dir)
        self.assertEqual(rt._siglip_source("hf-hub:a/b"), ("hf-hub:a/b", None))


def test_first_parallel_access_shares_one_runtime(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from brainmu_mcp.braintoken import runtime

    def create():
        time.sleep(.025)
        return object()

    monkeypatch.setattr(runtime, "_GLOBAL_RUNTIME", None)
    monkeypatch.setattr(runtime, "ModelRuntime", create)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(lambda _: runtime.get_runtime(), range(4)))) == 1
