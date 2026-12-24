"""Download with local BrainRosetta authorization and check the files before publishing them."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile

from .archive import _codebook, _metadata, inspect_dataset
from .catalog import dataset_detail

# Pin the helper binaries distributed separately from the official Python client.
_HELPERS = {
    "linux-amd64": "0d3dcf6f13ae2791fc13059aa657cc9e97d08aa4a0a77f50d18fe083713dc26b",
    "linux-arm64": "f75c19dbba556fabb51c52f4ebef2e9a126ae774d19115d596b681d4d27b4950",
    "mac-amd64": "0ce0c001932dc58564ea4609523b78399a0d89646a3b84e2de50ab4239336a0d",
    "mac-arm64": "dadd48095d17016a0d106886f1d97671f281622e5f64e2bacae43468561e9b05",
}


def _helper():
    from baai_flagdataset_ks3util.baai_prepare import HOME, PUBLIC, use_plat

    platform = use_plat().replace("aarch64", "arm64")
    if platform not in _HELPERS:
        raise ValueError(f"No verified BrainRosetta download helper for {platform}. Use a local archive.")
    tool = HOME / "ks3util"
    if not tool.exists():
        with TemporaryDirectory(dir=HOME) as tmp:
            candidate = Path(tmp) / tool.name
            with urlopen(f"{PUBLIC}utils/ks3util-{platform}", timeout=60) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Expected the official transfer helper over HTTPS.")
                with candidate.open("xb") as out:
                    shutil.copyfileobj(response, out)
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != _HELPERS[platform]:
                raise ValueError("Unexpected BrainRosetta helper SHA-256. Check the downloader version.")
            candidate.chmod(0o700)
            try:
                os.link(candidate, tool)
            except FileExistsError:
                pass  # Another client installed it first. Verify that copy below.
    if hashlib.sha256(tool.read_bytes()).hexdigest() != _HELPERS[platform]:
        raise ValueError("Unexpected installed BrainRosetta helper SHA-256. Check the downloader version.")
    return tool


def _authorize(dataset_id):
    from brainrosetta_downloader.download import authorize

    try:
        url, code = authorize(dataset_id)
    except (FileNotFoundError, KeyError, AssertionError):
        raise ValueError(
            "Log in locally in a terminal with the server environment activated. "
            "Keep access keys out of chat and tool inputs. "
            "(umask 077 && python -c 'from getpass import getpass; from brainrosetta_downloader.sdk import login; "
            "login(getpass(\"BrainRosetta AK: \"), getpass(\"BrainRosetta SK: \"))')"
        ) from None
    except json.JSONDecodeError:
        raise ValueError("BrainRosetta returned invalid JSON during authorization. Check the platform "
                         "download service or try the official CLI. No files were transferred.") from None
    except (Exception, SystemExit):
        # SDK errors can contain signed URLs or server messages.
        raise ValueError("BrainRosetta authorization failed. Check connectivity, local login and access.") from None
    if not isinstance(url, str) or not url.strip() or not re.fullmatch(r"[a-zA-Z0-9]{6}", str(code)):
        raise ValueError("BrainRosetta did not issue download authorization. Check dataset access and approval.")
    return url, str(code)


def _transfer(dataset_id, work, destination):
    """Use the verified transfer helper with private inputs and a checked exit code."""
    url, code = _authorize(dataset_id)

    # The SDK wrapper can report success even when the transfer process failed.
    auth = work / "authorization"
    config = work / "config"
    auth.write_text(url, encoding="utf-8")
    # share-cp requires the SDK's public endpoint even with a valid share URL.
    config.write_text("[Credentials]\nendpoint=ks3-cn-beijing.ksyuncs.com\n", encoding="utf-8")
    try:
        tool = _helper()
        subprocess.run([str(tool), "share-cp", f"file://{auth}", str(destination), "-c", str(config),
                        "-u", "-j", "5", "--proxy", "env", "--loglevel", "off"],
                       cwd=work, input=(code + "\n").encode(), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=3600)
    except PermissionError:
        raise ValueError("Check write permissions and whether ~/.sdk_download permits execution.") from None
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"BrainRosetta file transfer failed ({type(exc).__name__}). Check disk space "
                         "and connectivity. For large downloads use the official CLI.") from None


def _files(root: Path):
    """Identify regular data files before opening any manifest or following its references."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a BrainRosetta download directory.")
    count = size = rejected = 0
    manifests = []
    for file in root.rglob("*"):
        info = file.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            file.unlink()
            rejected += 1
            continue
        count += 1
        size += info.st_size
        if file.name == "manifest.json":
            manifests.append(file.relative_to(root))
    return count, size, rejected, manifests


def _inventory(root: Path, manifests):
    """Report usable v1 archives independently. A dataset may also contain unrelated files."""
    archives, warnings = [], []
    resolved = root.resolve()
    for manifest in manifests:
        folder = resolved / manifest.parent
        try:
            doc = json.loads((root / manifest).read_bytes())
            if not isinstance(doc, dict) or doc.get("schema_version") != "neurotoken_dataset_v1":
                continue
            report = inspect_dataset(folder)
            if not report["codebook_files_present"] or report["catalog_sessions"] != report["local_sessions"]:
                raise ValueError("Incomplete archive. Missing codebook, session metadata or shards.")
            _codebook(folder, doc)
            for row in doc["sessions"]:
                _metadata(folder, doc, row["session_id"])
                if any(not (folder / row["path"] / f).stat().st_size for f in row["data_files"]):
                    raise ValueError("Empty BrainRosetta data shard.")
        except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile) as exc:
            warnings.append(f"Skipped {manifest} during archive validation ({type(exc).__name__}: {exc}). "
                            "Files retained. Check this directory before use.")
            continue
        archives.append(dict(dataset_dir=str(root / manifest.parent), dataset=report["dataset"],
                             modalities=report["modalities"], local_sessions=report["local_sessions"]))
    return dict(archives=archives, warnings=warnings,
                validation="v1 metadata, codebook and shard presence" if archives else "files only")


def download_dataset(uri_name: str, output_dir: str) -> dict:
    target = Path(output_dir).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new output_dir, or inspect an existing local dataset.")
    detail = dataset_detail(uri_name)
    if not detail["data_ready"] or detail["access"] == "Unknown":
        raise ValueError("BrainRosetta has not confirmed data readiness and access type. Check " + detail["detail_url"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        data = work / "data"
        data.mkdir(mode=0o700)
        failure = None
        try:
            _transfer(detail["dataset_id"], work, data)
        except (ValueError, OSError) as exc:
            failure = exc
        count, size, rejected, manifests = _files(data)
        if rejected:
            failure = ValueError(f"Rejected {rejected} links or non-regular files from the download.")
        if target.exists() or target.is_symlink():
            failure = FileExistsError("The requested output_dir is already in use.")
        if not size:
            raise failure or ValueError("The BrainRosetta download returned no data files.")
        if failure:
            partial = target.with_name(f"{target.name}.incomplete-{work.name}")
            data.rename(partial)
            raise ValueError(f"{failure} Unverified files retained in {partial}.") from None
        data.rename(target)
    # Transfer is complete. A malformed archive must not discard any downloaded files.
    inventory = _inventory(target, manifests)
    return dict(status="warning" if inventory["warnings"] else "ok", output_dir=str(target),
                dataset_id=detail["dataset_id"], uri_name=uri_name, files=count, size_bytes=size, **inventory)
