"""Exercise the installer offline with an isolated checkout and recorded uv calls."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

import packaging


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash")
class SetupEnvTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="setup test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.setup = scripts / "setup_env.sh"
        shutil.copy(Path(__file__).resolve().parents[1] / "scripts/setup_env.sh", self.setup)
        self.log = self.root / "install.log"
        self.env = dict(HOME=str(self.root), TMPDIR=str(self.root), PATH=f"{scripts}:{os.environ['PATH']}",
                        CUDA_VISIBLE_DEVICES="", UV_DEFAULT_INDEX="https://example.invalid/simple")
        self.script("uv", '''
case "$1 $2" in
  "python install"|"venv --clear") ;;
  "python find") echo "$UV_PYTHON_INSTALL_DIR/bin/python" ;;
  "pip install")
    if [[ "$3" == --help ]]; then echo --torch-backend; exit 0; fi
    printf '%s\\n' "$@" >> "$HOME/install.log"
    exit "${INSTALL_STATUS:-0}" ;;
  *) exit 99 ;;
esac
''')

    def script(self, name, body):
        path = self.root / "scripts" / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)

    def install(self, *args, status=0):
        result = subprocess.run(["bash", self.setup, "--no-register", *args], env=self.env, cwd=self.root,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result

    def test_old_environment_requires_explicit_reinstall_even_if_moved(self):
        config = self.root / ".venv/pyvenv.cfg"
        config.parent.mkdir()
        for line in ("version = 3.11.9", "version_info = 3.10.15"):
            with self.subTest(config=line):
                config.write_text(line)
                result = self.install(status=1)
                self.assertIn("--reinstall", result.stderr)
                self.assertEqual(config.read_text(), line)
                self.assertFalse(self.log.exists())

    def test_no_uv_rejects_old_python_before_creating_venv(self):
        scripts = self.setup.parent
        (scripts / "uv").unlink()
        for tool in ("bash", "dirname"):
            (scripts / tool).symlink_to(shutil.which(tool))
        self.env["PATH"] = str(scripts)
        # Run the installer probe with a simulated legacy interpreter.
        self.script("python3", f'''
[[ "$1" == -c ]] || exit 99
exec {shlex.quote(sys.executable)} -c "import venv, ensurepip, sys; sys.version_info=(3, 11); $2"
''')
        result = self.install(status=1)
        self.assertIn("Python 3.12+", result.stderr)
        self.assertFalse((self.root / ".venv").exists())

    def test_cpu_install_preserves_previous_environment_on_failure(self):
        self.script("uname", 'if [[ "$1" == -s ]]; then echo Linux; else echo x86_64; fi')
        self.script("nvidia-smi", "echo 535.54")
        sentinel = self.root / ".venv/previous"
        sentinel.parent.mkdir()
        sentinel.touch()
        self.env["INSTALL_STATUS"] = "42"
        self.install("--reinstall", status=42)
        args = self.log.read_text().splitlines()
        self.assertEqual(args[args.index("--torch-backend") + 1], "cpu")
        self.assertEqual(args[args.index("-e") + 1], str(self.root))
        self.assertTrue(sentinel.exists())
        self.assertFalse(list(self.root.glob(".venv.old.*")))

    def test_custom_torch_index_takes_precedence(self):
        index = "https://example.invalid/wheels"
        self.env["INSTALL_STATUS"] = "1"
        self.install("--torch-index-url", index, status=1)
        args = self.log.read_text().splitlines()
        self.assertEqual(args[args.index("--index") + 1], index)
        self.assertEqual(args.count("--index"), 1)
        self.assertEqual(args[-2:], ["torch", "torchvision"])

    def test_reuse_refreshes_missing_requirements_and_adds_vision_on_request(self):
        # Keep the actual interpreter, metadata checks and import checks.
        venv.EnvBuilder(symlinks=True).create(self.root / ".venv")
        site = self.root / f".venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        (site / "packaging").symlink_to(Path(packaging.__file__).parent)
        (self.root / "pyproject.toml").write_text('''
[project]
name = "brainmu-mcp"
version = "1"
dependencies = ["brainrosetta-downloader==0.2.0"]
[project.optional-dependencies]
vision = ["open_clip_torch>=2.24"]
''')
        (site / "brainmu_mcp-1.dist-info").mkdir()
        (site / "brainmu_mcp-1.dist-info/METADATA").write_text("Name: brainmu-mcp\nVersion: 1\n")
        src = self.root / "src/brainmu_mcp"
        vendor = self.root / "vendor/inference"
        src.mkdir(parents=True)
        vendor.mkdir(parents=True)
        (site / "checkout.pth").write_text(f"{src.parent}\n{vendor}\n")
        (src / "__init__.py").touch()
        (src / "server.py").write_text("mcp = None")
        (vendor / "brainmu_tokenizer_v2.py").write_text("public_checkpoint = None")
        for name in ("mcp", "torch", "torchvision", "timm", "scipy", "sklearn", "matplotlib"):
            (site / f"{name}.py").touch()

        self.install()
        self.assertEqual(self.log.read_text().splitlines()[-2:], ["-e", str(self.root)])
        self.log.unlink()
        (site / "brainrosetta_downloader-0.2.0.dist-info").mkdir()
        (site / "brainrosetta_downloader-0.2.0.dist-info/METADATA").write_text(
            "Name: brainrosetta-downloader\nVersion: 0.2.0\n")
        self.install()
        self.assertFalse(self.log.exists())

        # A build in the checkout can advertise the new version before it is installed.
        egg = self.root / "brainmu_mcp.egg-info"
        egg.mkdir()
        (egg / "PKG-INFO").write_text("Name: brainmu-mcp\nVersion: 1\n")
        installed = site / "brainmu_mcp-1.dist-info/METADATA"
        installed.write_text("Name: brainmu-mcp\nVersion: 0\n")
        self.install()
        self.assertEqual(self.log.read_text().splitlines()[-2:], ["-e", str(self.root)])
        self.log.unlink()
        installed.write_text("Name: brainmu-mcp\nVersion: 1\n")

        for name in ("av", "open_clip", "sentencepiece", "transformers"):
            (site / f"{name}.py").touch()
        self.install("--vision")
        self.assertEqual(self.log.read_text().splitlines()[-2:], ["-e", f"{self.root}[vision]"])
