"""Build a reproducible source bundle from committed public files."""
from __future__ import annotations

import gzip
import hashlib
import io
import subprocess
import tarfile
import tomllib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    ".gitignore", "pyproject.toml", "README.md", "README_CN.md", "LICENSE", "NOTICE",
    "configs/default_assets.toml",
    "docs/guide.md", "docs/guide_CN.md",
    "docs/images/logo-horizontal-dark.svg", "docs/images/logo-horizontal-light.svg",
    "docs/images/mark-dark.svg", "docs/images/mark-light.svg",
    "examples/README.md", "examples/README_CN.md", "examples/_client.py", "examples/verify_mcp.py",
    "scripts/package_release.py", "scripts/run_stdio.sh", "scripts/setup_env.sh",
    "vendor/inference/pyproject.toml", "vendor/inference/BUILD.json",
}


def source_files(archive: tarfile.TarFile):
    names = {m.name for m in archive if m.isfile()}
    missing = FILES - names
    if missing:
        raise SystemExit(f"Required files absent from HEAD: {sorted(missing)}")
    project = tomllib.loads(archive.extractfile("pyproject.toml").read().decode())
    files = FILES.copy()
    for root in ("tests", "vendor/inference/tests"):
        files.update(n for n in names if PurePosixPath(n).parent == PurePosixPath(root)
                     and PurePosixPath(n).match("test_*.py"))
    packages = project["tool"]["setuptools"]
    for package, root in packages["package-dir"].items():
        files.update(n for n in names if n.startswith(root + "/") and n.endswith(".py"))
        for pattern in packages["package-data"].get(package, []):
            matches = {n for n in names if n.startswith(root + "/") and PurePosixPath(n).match(root + "/" + pattern)}
            if not matches:
                raise SystemExit(f"Missing package data in HEAD: {package}/{pattern}")
            files.update(matches)
    contents = {name: archive.extractfile(name).read() for name in files}
    return project["project"]["version"], contents


def main() -> None:
    if not (ROOT / ".git").exists():
        raise SystemExit("Run from a Git checkout to package HEAD. Install this source bundle with scripts/setup_env.sh.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    data = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        version, contents = source_files(archive)
    output = ROOT / "dist" / f"brainmu-mcp-{version}.tar.gz"
    output.parent.mkdir(exist_ok=True)
    with gzip.GzipFile(output, "wb", mtime=0) as stream, tarfile.open(fileobj=stream, mode="w") as archive:
        for name, payload in sorted(contents.items()):
            entry = tarfile.TarInfo("brainmu-mcp/" + name)
            entry.mode = 0o755 if name.endswith(".sh") else 0o644
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
    print(f"Git commit {commit}")
    print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
