"""Exercise local publishing and SDK failures without credentials or network access."""
import hashlib
import io
import json
import subprocess
from unittest.mock import Mock

import pytest

from brainmu_mcp.brainrosetta import download


@pytest.fixture
def detail(monkeypatch):
    record = dict(dataset_id="42", data_ready=True, access="Open Access", detail_url="https://example.org/")
    monkeypatch.setattr(download, "dataset_detail", lambda _: record)
    return record


def test_no_login_or_transfer_for_pending_and_existing(tmp_path, detail, monkeypatch):
    call = Mock()
    monkeypatch.setattr(download, "_transfer", call)
    with pytest.raises(FileExistsError):
        download.download_dataset("fixture", str(tmp_path))
    detail["data_ready"] = False
    with pytest.raises(ValueError, match="readiness"):
        download.download_dataset("fixture", str(tmp_path / "new"))
    call.assert_not_called()


@pytest.mark.parametrize("failure,reason", [
    (FileNotFoundError("private"), "locally"), (json.JSONDecodeError("private", "", 0), "invalid JSON"),
    (SystemExit("private"), "authorization failed"), (RuntimeError("private"), "authorization failed"),
    (("", ""), "did not issue"),
])
def test_redact_authorization_errors_and_cleanup(tmp_path, detail, monkeypatch, failure, reason):
    detail["access"] = "Request Access"
    monkeypatch.setattr("brainrosetta_downloader.download.authorize", Mock(side_effect=[failure]))
    with pytest.raises(ValueError, match=reason) as info:
        download.download_dataset("fixture", str(tmp_path / "new"))
    assert "private" not in str(info.value)
    if reason == "locally":
        assert "getpass" in str(info.value)
        assert "--ak" not in str(info.value) and "--sk" not in str(info.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [subprocess.CalledProcessError, subprocess.TimeoutExpired])
def test_checked_transfer_and_non_token_files(tmp_path, detail, monkeypatch, tmp_path_factory, error):
    monkeypatch.setattr("brainrosetta_downloader.download.authorize", lambda _: ("private-url", "a12345"))

    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    from baai_flagdataset_ks3util import baai_prepare

    cache = tmp_path_factory.mktemp("sdk")
    monkeypatch.setattr(baai_prepare, "HOME", cache)
    monkeypatch.setattr(baai_prepare, "use_plat", lambda: "linux-aarch64")
    monkeypatch.setitem(download._HELPERS, "linux-arm64", hashlib.sha256(b"fake").hexdigest())

    def helper(url, timeout):
        assert url.startswith("https://") and url.endswith("linux-arm64")
        response = io.BytesIO(b"fake")
        response.geturl = lambda: url
        return response

    def run(args, **kwargs):
        assert "private-url" not in str(args) and "a12345" not in str(args)
        assert kwargs["check"] and kwargs["input"] == b"a12345\n"
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert args[2] == "file://" + str(kwargs["cwd"] / "authorization")
        config = kwargs["cwd"] / "config"
        assert args[args.index("-c") + 1] == str(config)
        assert config.read_text() == "[Credentials]\nendpoint=ks3-cn-beijing.ksyuncs.com\n"
        folder = kwargs["cwd"] / "data"
        (folder / "manifest.json").write_text('{"classes":[]}')
        (folder / "trial.h5").write_bytes(b"trial")
        if fail:
            if error is subprocess.TimeoutExpired:
                raise error(args, kwargs["timeout"])
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(download, "urlopen", helper)
    monkeypatch.setattr(download.subprocess, "run", run)
    target = tmp_path / "new"
    fail = True
    with pytest.raises(ValueError, match=error.__name__):
        download.download_dataset("fixture", str(target))
    [partial] = tmp_path.glob("new.incomplete-*")
    assert not target.exists()
    assert sorted(p.name for p in partial.iterdir()) == ["manifest.json", "trial.h5"]
    monkeypatch.setattr(download, "urlopen", lambda *a, **kw: pytest.fail("re-downloaded helper"))
    fail = False
    result = download.download_dataset("fixture", str(target))
    assert result["files"] == 2 and result["validation"] == "files only" and not result["archives"]
    assert sorted(p.name for p in target.iterdir()) == ["manifest.json", "trial.h5"]
    assert set(tmp_path.iterdir()) == {target, partial}
    (cache / "ks3util").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        download._helper()


def test_empty_download_is_not_published(tmp_path, detail, monkeypatch):
    monkeypatch.setattr(download, "_transfer", lambda *args: None)
    with pytest.raises(ValueError, match="no data"):
        download.download_dataset("fixture", str(tmp_path / "new"))
    assert not list(tmp_path.iterdir())


def test_unusable_manifests_preserve_transferred_data(tmp_path, detail, monkeypatch):
    def transfer(key, work, data):
        (work / "authorization").write_text("private")
        (data / "trial.h5").write_bytes(b"data")
        (data / "manifest.json").write_text("malformed")
        (data / "sub").mkdir()
        (data / "sub/manifest.json").write_text('{"schema_version": "neurotoken_dataset_v1"}')

    monkeypatch.setattr(download, "_transfer", transfer)
    target = tmp_path / "new"
    result = download.download_dataset("fixture", str(target))
    assert result["files"] == 3 and result["archives"] == []
    assert result["status"] == "warning" and len(result["warnings"]) == 2
    assert "sub/manifest.json" in " ".join(result["warnings"])
    assert (target / "trial.h5").read_bytes() == b"data"
    assert not (target / "authorization").exists()
    assert list(tmp_path.iterdir()) == [target]


def test_links_are_never_published_or_followed(tmp_path, detail, monkeypatch):
    def transfer(key, work, data):
        secret = work / "authorization"
        secret.write_text("private")
        (data / "manifest.json").symlink_to(secret)
        (data / "fake").hardlink_to(secret)
        (data / "dir").symlink_to(work, target_is_directory=True)
        (data / "trial.h5").write_bytes(b"data")

    monkeypatch.setattr(download, "_transfer", transfer)
    target = tmp_path / "new"
    with pytest.raises(ValueError, match="Rejected 3") as info:
        download.download_dataset("fixture", str(target))
    assert not target.exists()
    [partial] = tmp_path.glob("new.incomplete-*")
    assert str(partial) in str(info.value)
    assert list(partial.iterdir()) == [partial / "trial.h5"]
