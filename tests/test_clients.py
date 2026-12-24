"""Exercise the same installer against editable checkouts and packaged builds."""

import json
from pathlib import Path

import pytest

from brainmu_mcp import clients
from brainmu_mcp.server import main


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(clients.shutil, "which", lambda _: None)
    return tmp_path


def test_packaged_skill_matches_single_source():
    source = Path(__file__).resolve().parents[1] / "skills" / clients.SKILL_NAME / "SKILL.md"
    assert source.is_file() and not source.is_symlink()
    assert clients.bundled_skill_path().read_bytes() == source.read_bytes()


def test_install_targets_only_detected_or_selected_client(home, monkeypatch):
    assert clients.install_bundled_skill() == []
    codex = home / "custom-codex"
    monkeypatch.setenv("CODEX_HOME", str(codex))
    skill = codex / "skills" / clients.SKILL_NAME / "SKILL.md"
    assert clients.install_bundled_skill() == [str(skill)]
    assert skill.read_bytes() == clients.bundled_skill_path().read_bytes()
    assert not (home / ".claude").exists()
    skill.write_text("previous version")
    main(["--install-skill", "--client", "claude"])
    assert skill.read_text() == "previous version"
    claude_skill = home / ".claude" / "skills" / clients.SKILL_NAME / "SKILL.md"
    assert claude_skill.read_bytes() == clients.bundled_skill_path().read_bytes()
    main(["--install-skill", "--client", "codex"])
    assert skill.read_bytes() == claude_skill.read_bytes()
    assert not (home / ".codex").exists()


def test_register_single_client_and_preserve_remote(home):
    launcher = home / "launcher"
    launcher.touch(mode=0o700)
    remote = home / ".claude.json"
    original = json.dumps({"mcpServers": {"brainmu": {"url": "http://localhost:8765/mcp"}}})
    remote.write_text(original)
    main(["--register-clients", "--launcher", str(launcher), "--client", "codex"])
    config = home / ".codex/config.toml"
    assert "tool_timeout_sec = 3900" in config.read_text()
    config.write_text(config.read_text().replace("3900", "2200"))
    main(["--register-clients", "--launcher", str(launcher), "--client", "codex"])
    assert "tool_timeout_sec = 2200" in config.read_text()
    assert (home / ".codex/skills" / clients.SKILL_NAME / "SKILL.md").is_file()
    result = clients.register_agent_clients(launcher, client="claude")
    assert result["skipped_clients"] and not result["installed_skill"]
    assert remote.read_text() == original
    assert not (home / ".claude").exists()


def test_client_config_preserves_relative_symlink(home):
    target = home / "real.toml"
    target.write_text('model = "local"\n')
    link = home / "config.toml"
    link.symlink_to(target.name)
    clients._upsert_codex_config(link, home / "launcher")
    assert link.is_symlink()
    assert '[mcp_servers.brainmu]' in target.read_text()
    assert 'model = "local"' in target.read_text()


@pytest.mark.parametrize("command,args", [
    ("python", ["-m", "brainmu_mcp.server", "--read-only"]),
    ("uv", ["run", "brainmu-mcp", "--all-tools"]),
    ("uv", ["--directory", "/opt/research", "run", "brainmu-mcp"]),
    ("/opt/custom-start", []),
])
def test_registration_preserves_wrapper_commands(home, command, args):
    client = {"command": command, "args": args}
    claude, codex = home / "claude.json", home / "config.toml"
    claude.write_text(json.dumps({"mcpServers": {"brainmu": client}}))
    codex.write_text(f'[mcp_servers.brainmu]\ncommand = "{command}"\nargs = {json.dumps(args)}\n')
    for file, install in [(claude, clients._upsert_claude_config), (codex, clients._upsert_codex_config)]:
        previous = file.read_bytes()
        assert install(file, home / "run_stdio.sh") is None
        assert file.read_bytes() == previous
