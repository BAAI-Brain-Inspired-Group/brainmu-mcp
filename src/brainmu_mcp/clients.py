"""Install the workflow skill and register local stdio launchers."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

SKILL_NAME = "brainmu-neural-analysis"


def bundled_skill_path() -> Path:
    """Resolve the wheel resource or the same source in an editable checkout."""
    package = Path(__file__).resolve().parent
    packaged = package / "skill" / "SKILL.md"
    return packaged if packaged.is_file() else package.parents[1] / "skills" / SKILL_NAME / "SKILL.md"


def _client_dirs(client: str | None) -> dict[str, Path]:
    home = Path.home()
    codex = Path(os.environ.get("CODEX_HOME") or home / ".codex").expanduser()
    claude = home / ".claude"
    if client:
        return {client: {"codex": codex, "claude": claude}[client]}
    detected = {}
    if shutil.which("codex") or codex.is_dir() or os.environ.get("CODEX_HOME"):
        detected["codex"] = codex
    if shutil.which("claude") or (home / ".claude.json").is_file() or claude.is_dir():
        detected["claude"] = claude
    return detected


def _install_skill(client_dir: Path) -> str:
    src = bundled_skill_path()
    dest = client_dir / "skills" / SKILL_NAME / "SKILL.md"
    if not dest.is_file() or src.read_bytes() != dest.read_bytes():
        _atomic_write_text(dest, src.read_text(encoding="utf-8"))
    return str(dest)


def install_bundled_skill(client: str | None = None) -> list[str]:
    return [_install_skill(directory) for directory in _client_dirs(client).values()]


def _atomic_write_text(path: Path, content: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _direct_stdio(server: dict, launcher: Path) -> bool:
    """Only replace a known Brainmu launcher. Wrapper arguments belong to their command."""
    if not isinstance(server, dict) or "url" in server or server.get("type", "stdio") != "stdio":
        return False
    command = server.get("command")
    return (not command or command == str(launcher)
            or Path(command).name in {"run_stdio.sh", "brainmu-mcp"})


def _upsert_codex_config(config_path: Path, launcher_path: Path) -> str | None:
    existing = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    previous = tomllib.loads(existing).get("mcp_servers", {}).get("brainmu", {})
    if not _direct_stdio(previous, launcher_path):
        return None

    desired_pairs = [
        ("command", json.dumps(str(launcher_path))),
        ("startup_timeout_sec", "60"),
        ("tool_timeout_sec", "3900"),
        ("supports_parallel_tool_calls", "false"),
    ]
    desired_pairs = [(k, v) for k, v in desired_pairs if k == "command" or k not in previous]
    desired_keys = {k for k, _ in desired_pairs}

    lines = existing.splitlines()
    header_re = re.compile(r"^\s*\[mcp_servers\.brainmu\]\s*(?:#.*)?$")
    any_table_re = re.compile(r"^\s*\[.+\]\s*(?:#.*)?$")

    start_idx = next((i for i, ln in enumerate(lines) if header_re.match(ln)), None)
    if start_idx is None:
        block = ["[mcp_servers.brainmu]", *(f"{k} = {v}" for k, v in desired_pairs)]
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(block)
        new_text = "\n".join(lines).rstrip("\n") + "\n"
    else:
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if any_table_re.match(lines[j]):
                end_idx = j
                break

        preserved_body: list[str] = []
        trailing_blanks: list[str] = []
        body_lines = lines[start_idx + 1 : end_idx]
        while body_lines and not body_lines[-1].strip():
            trailing_blanks.insert(0, body_lines.pop())

        key_re = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")
        for ln in body_lines:
            m = key_re.match(ln)
            if m and m.group(1) in desired_keys:
                continue
            preserved_body.append(ln)

        new_section = [lines[start_idx], *(f"{k} = {v}" for k, v in desired_pairs), *preserved_body, *trailing_blanks]
        new_lines = lines[:start_idx] + new_section + lines[end_idx:]
        new_text = "\n".join(new_lines).rstrip("\n") + "\n"

    # Verify valid TOML before atomic replace.
    parsed = tomllib.loads(new_text)
    if parsed["mcp_servers"]["brainmu"]["command"] != str(launcher_path):
        raise ValueError("Could not set the brainmu command in the Codex configuration.")
    _atomic_write_text(config_path, new_text)
    return str(config_path)


def _upsert_claude_config(config_path: Path, launcher_path: Path) -> str | None:
    data: dict[str, Any] = {}
    if config_path.is_file():
        raw = config_path.read_text(encoding="utf-8").strip()
        if raw:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object in {config_path}")
            data = parsed

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"Expected 'mcpServers' object in {config_path}")

    prev = servers.get("brainmu", {})
    if not _direct_stdio(prev, launcher_path):
        return None
    servers["brainmu"] = {**prev, "type": "stdio", "command": str(launcher_path)}

    _atomic_write_text(config_path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return str(config_path)


def register_agent_clients(launcher_path: Path | None = None, client: str | None = None) -> dict[str, Any]:
    """Register the selected client or detected clients, preserving remote connections."""
    from .config import PACKAGE_ROOT

    launcher = (launcher_path or (PACKAGE_ROOT / "scripts" / "run_stdio.sh")).expanduser().resolve()
    if not launcher_path and not launcher.is_file():
        launcher = Path(sys.executable).with_name("brainmu-mcp")
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise FileNotFoundError(f"Choose an executable MCP server with --launcher. Missing {launcher}.")

    result: dict[str, Any] = {
        "launcher": str(launcher),
        "installed_skill": [],
        "registered_clients": {},
        "skipped_clients": [],
    }
    for name, directory in _client_dirs(client).items():
        if name == "codex":
            updated = _upsert_codex_config(directory / "config.toml", launcher)
        else:
            name = "claude_code"
            updated = _upsert_claude_config(Path.home() / ".claude.json", launcher)
        if updated:
            result["registered_clients"][name] = updated
            result["installed_skill"].append(_install_skill(directory))
        else:
            result["skipped_clients"].append(f"{name} (existing remote connection or custom command)")
    return result
