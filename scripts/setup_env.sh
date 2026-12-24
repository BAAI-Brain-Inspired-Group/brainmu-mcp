#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"
OLD_VENV_DIR=""
LAUNCHER="${PROJECT_ROOT}/scripts/run_stdio.sh"

REINSTALL=0
VISION=0
REGISTER_CLIENTS=1
CLIENT_OPTIONS=()
TORCH_INDEX_URL="${BRAINMU_TORCH_INDEX_URL:-}"
CPU_INDEX_URL="https://download.pytorch.org/whl/cpu"
PROJECT_SPEC="${PROJECT_ROOT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reinstall)
      REINSTALL=1
      shift
      ;;
    --vision)
      VISION=1
      PROJECT_SPEC="${PROJECT_ROOT}[vision]"
      shift
      ;;
    --no-register)
      REGISTER_CLIENTS=0
      shift
      ;;
    --client)
      if [[ "${2:-}" != codex && "${2:-}" != claude ]]; then
        echo "Use --client codex or --client claude" >&2
        exit 2
      fi
      CLIENT_OPTIONS=(--client "$2")
      shift 2
      ;;
    --torch-index-url)
      if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
        echo "Missing URL after --torch-index-url" >&2
        exit 2
      fi
      TORCH_INDEX_URL="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/setup_env.sh [OPTIONS]

Use uv to install Python 3.12, or provide Python 3.12+ with venv and ensurepip.

One-step setup for brainmu-mcp:
  1. Builds (or reuses if already prebuilt) a self-contained, isolated .venv
     that never touches the user's default Python environment and never inherits
     conflicting system packages.
  2. Installs the bundled brainmu-neural-analysis skill and registers the MCP
     server (with recommended timeouts) in detected Codex / Claude Code configs.

Options:
  --reinstall              Force rebuilding .venv even if a healthy isolated venv exists
  --vision                 Add optional image, text and video dependencies
  --client codex|claude    Limit registration and skill installation to one client
  --no-register            Only build/verify .venv; skip Codex/Claude registration & skill install
  --torch-index-url <URL>  Override PyTorch wheel index (or set BRAINMU_TORCH_INDEX_URL)
                           Linux x86_64 defaults to CPU wheels without a visible NVIDIA GPU
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (use --help for usage)" >&2
      exit 2
      ;;
  esac
done

# Isolate from host Python environment variables and host PyTorch shared libraries.
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export BRAINMU_PROJECT_ROOT="${PROJECT_ROOT}"

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  _clean_ld=""
  _old_ifs="${IFS}"
  IFS=':'
  for _p in ${LD_LIBRARY_PATH}; do
    [[ -z "${_p}" ]] && continue
    case "${_p}" in
      *dist-packages*|*site-packages*)
        continue
        ;;
    esac
    if [[ -z "${_clean_ld}" ]]; then
      _clean_ld="${_p}"
    else
      _clean_ld="${_clean_ld}:${_p}"
    fi
  done
  IFS="${_old_ifs}"
  if [[ -n "${_clean_ld}" ]]; then
    export LD_LIBRARY_PATH="${_clean_ld}"
  else
    unset LD_LIBRARY_PATH
  fi
fi

is_healthy_isolated_venv() {
  [[ -x "${VENV_DIR}/bin/python" && -f "${VENV_DIR}/pyvenv.cfg" ]] || return 1
  if grep -qiE '^include-system-site-packages[[:space:]]*=[[:space:]]*true' "${VENV_DIR}/pyvenv.cfg"; then
    return 1
  fi
  if [[ -d "${PROJECT_ROOT}/.python" ]]; then
    local cfg_home
    cfg_home="$(grep -E '^home[[:space:]]*=' "${VENV_DIR}/pyvenv.cfg" | head -n 1 | cut -d= -f2- | xargs || true)"
    if [[ -z "${cfg_home}" || "${cfg_home}" != "${PROJECT_ROOT}/.python/"* ]]; then
      return 1
    fi
  fi
  "${VENV_DIR}/bin/python" -c \
    "import pathlib, sys, brainmu_mcp, brainmu_tokenizer_v2, mcp, torch, torchvision, timm, scipy, sklearn, matplotlib
root = pathlib.Path(sys.argv[1]).resolve()
venv = (root / '.venv').resolve()
assert pathlib.Path(sys.prefix).resolve() == venv, f'sys.prefix mismatch: {sys.prefix} != {venv}'
if (root / '.python').is_dir():
    assert pathlib.Path(sys.base_prefix).resolve().is_relative_to((root / '.python').resolve()), f'base_prefix outside .python: {sys.base_prefix}'
assert pathlib.Path(brainmu_mcp.__file__).resolve().is_relative_to(root / 'src'), f'brainmu_mcp imported outside project root: {brainmu_mcp.__file__}'
" "${PROJECT_ROOT}" \
    >/dev/null 2>&1
}

relocate_copied_venv() {
  # Fast in-place relocation when a prebuilt brainmu-mcp directory (including .python + .venv)
  # was copied or moved to a new path, avoiding re-downloading PyTorch/CUDA wheels.
  [[ -w "${PROJECT_ROOT}" && -d "${VENV_DIR}" && -f "${VENV_DIR}/pyvenv.cfg" && -d "${PROJECT_ROOT}/.python" ]] || return 1
  if grep -qiE '^include-system-site-packages[[:space:]]*=[[:space:]]*true' "${VENV_DIR}/pyvenv.cfg"; then
    return 1
  fi

  local py_ver_dir=""
  local cand
  for cand in "${PROJECT_ROOT}/.python"/cpython-3.12.*-*; do
    if [[ -d "${cand}" && ! -L "${cand}" && -x "${cand}/bin/python3.12" ]]; then
      py_ver_dir="${cand}"
      break
    fi
  done
  [[ -n "${py_ver_dir}" ]] || return 1

  local py_ver_name
  py_ver_name="$(basename "${py_ver_dir}")"
  local py_bin="${py_ver_dir}/bin/python3.12"

  # Normalize symlinks inside .python and .venv to relative paths within PROJECT_ROOT.
  if [[ -L "${PROJECT_ROOT}/.python/cpython-3.12-linux-x86_64-gnu" ]]; then
    ln -sfn "${py_ver_name}" "${PROJECT_ROOT}/.python/cpython-3.12-linux-x86_64-gnu"
  fi
  ln -sfn "../../.python/${py_ver_name}/bin/python3.12" "${VENV_DIR}/bin/python"
  ln -sfn "python" "${VENV_DIR}/bin/python3"
  ln -sfn "python" "${VENV_DIR}/bin/python3.12"

  # Rewrite pyvenv.cfg, editable .pth files, and .venv/bin text wrappers using the bundled Python itself.
  "${py_bin}" - "${PROJECT_ROOT}" "${py_ver_dir}" <<'PY'
import os, re, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
py_ver_dir = Path(sys.argv[2]).resolve()
venv_dir = root / ".venv"
cfg_path = venv_dir / "pyvenv.cfg"

cfg_text = cfg_path.read_text(encoding="utf-8")
m = re.search(r"^home\s*=\s*(.+)$", cfg_text, flags=re.MULTILINE)
old_root = None
if m:
    old_home = m.group(1).strip()
    marker = "/.python/"
    if marker in old_home:
        old_root = old_home.split(marker, 1)[0]

new_home = str(py_ver_dir / "bin")
new_cfg = re.sub(r"^home\s*=.*$", f"home = {new_home}", cfg_text, count=1, flags=re.MULTILINE)
cfg_path.write_text(new_cfg, encoding="utf-8")

# Resolve both editable packages from the relocated source tree.
for sp in venv_dir.glob("lib/python*/site-packages"):
    for pth in sp.glob("__editable__.brainmu_mcp*.pth"):
        pth.unlink()  # An installer may have hard-linked this file into a cache.
        pth.write_text(f"{root / 'src'}\n{root / 'vendor/inference'}\n", encoding="utf-8")

# Rewrite shebangs and activate scripts in .venv/bin/
old_venv = f"{old_root}/.venv" if old_root else None
new_venv = str(venv_dir)
new_shebang = f"#!{new_venv}/bin/python"
bin_dir = venv_dir / "bin"
for item in bin_dir.iterdir():
    if not item.is_file() or item.is_symlink():
        continue
    data = item.read_bytes()
    if b"\x00" in data[:4096]:
        continue  # skip ELF binaries
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        continue
    updated = text
    if updated.startswith("#!") and "/.venv/bin/python" in updated.splitlines()[0]:
        first, *rest = updated.splitlines(keepends=True)
        updated = new_shebang + ("\n" if first.endswith("\n") else "") + "".join(rest)
    if old_venv and old_venv != new_venv and old_venv in updated:
        updated = updated.replace(old_venv, new_venv)
    if old_root and old_root != str(root) and old_root in updated:
        updated = updated.replace(old_root, str(root))
    if updated != text:
        mode = item.stat().st_mode
        item.write_text(updated, encoding="utf-8")
        os.chmod(item, mode)
PY

  chmod +x "${LAUNCHER}" 2>/dev/null || true
  is_healthy_isolated_venv
}

has_cn_mirror_hint() {
  grep -qiE 'ustc|tuna|aliyun|tsinghua|bfsu|nju' /etc/pip.conf "${HOME}/.config/pip/pip.conf" 2>/dev/null \
    || [[ "${HF_ENDPOINT:-}" == *"hf-mirror"* ]]
}

detect_torch_index_url() {
  if [[ -n "${TORCH_INDEX_URL}" ]]; then
    printf '%s' "${TORCH_INDEX_URL}"
    return
  fi
  if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    return
  fi
  local drv_major="" cuda_tag=""
  if [[ -n "${CUDA_VISIBLE_DEVICES-all}" && "${CUDA_VISIBLE_DEVICES-}" != -1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    drv_major="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1 | tr -dc '0-9' || true)"
  fi
  if [[ -z "${drv_major}" ]]; then
    printf '%s' "${CPU_INDEX_URL}"
    return
  elif (( drv_major < 550 )); then
    cuda_tag="cu121"
  elif (( drv_major < 570 )); then
    cuda_tag="cu124"
  fi
  if [[ -n "${cuda_tag}" ]]; then
    if has_cn_mirror_hint; then
      printf '%s' "https://mirrors.nju.edu.cn/pytorch/whl/${cuda_tag}"
    else
      printf '%s' "https://download.pytorch.org/whl/${cuda_tag}"
    fi
  fi
}

# Both venv (version) and uv (version_info) record the Python version, even
# when the interpreter symlink is broken after moving a checkout.
if [[ "${REINSTALL}" -eq 0 && -f "${VENV_DIR}/pyvenv.cfg" ]] &&
    grep -Eq '^version(_info)?[[:space:]]*=[[:space:]]*3\.([0-9]|1[01])(\.|$)' "${VENV_DIR}/pyvenv.cfg"; then
  echo "The existing .venv uses Python older than 3.12. It has been left unchanged." >&2
  echo "Install uv or Python 3.12+ with venv and ensurepip, then run ./scripts/setup_env.sh --reinstall." >&2
  exit 1
fi

if [[ "${REINSTALL}" -eq 0 ]] && is_healthy_isolated_venv; then
  echo "[brainmu-mcp] Reusing prebuilt isolated environment: ${VENV_DIR}"
elif [[ "${REINSTALL}" -eq 0 ]] && relocate_copied_venv; then
  echo "[brainmu-mcp] Relocated copied isolated environment in place to ${VENV_DIR} (no re-download needed)."
else
  if [[ ! -w "${PROJECT_ROOT}" ]]; then
    echo "ERROR: ${PROJECT_ROOT} is not writable and no healthy prebuilt .venv was found." >&2
    exit 1
  fi

  if ! command -v uv >/dev/null 2>&1 && ! python3 -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 12))'; then
    echo "Install uv or Python 3.12+ with venv and ensurepip before running setup." >&2
    exit 1
  fi
  cd "${PROJECT_ROOT}"
  RESOLVED_TORCH_INDEX="$(detect_torch_index_url)"
  TMP_CONSTRAINTS="$(mktemp)"
  finish_setup() {
    rm -f "${TMP_CONSTRAINTS}"
    if [[ -n "${OLD_VENV_DIR}" && -d "${OLD_VENV_DIR}/venv" ]]; then
      rm -rf "${VENV_DIR}"
      mv "${OLD_VENV_DIR}/venv" "${VENV_DIR}"
      rmdir "${OLD_VENV_DIR}"
      echo "[brainmu-mcp] Restored the previous environment." >&2
    fi
  }
  trap finish_setup EXIT
  if [[ -e "${VENV_DIR}" ]]; then
    OLD_VENV_DIR="$(mktemp -d "${PROJECT_ROOT}/.venv.old.XXXXXXXX")"
    mv "${VENV_DIR}" "${OLD_VENV_DIR}/venv"
  fi

  if command -v uv >/dev/null 2>&1; then
    export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
    if [[ -z "${UV_DEFAULT_INDEX:-}" ]]; then
      _pip_idx="$(grep -hiE '^[[:space:]]*index-url[[:space:]]*=' /etc/pip.conf "${HOME}/.config/pip/pip.conf" 2>/dev/null | tail -n 1 | cut -d= -f2- | xargs || true)"
      if [[ -n "${_pip_idx}" ]]; then
        export UV_DEFAULT_INDEX="${_pip_idx}"
      fi
    fi
    PYPI_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.org/simple}"
    export UV_PYTHON_INSTALL_DIR="${PROJECT_ROOT}/.python"
    if [[ -z "${UV_PYTHON_INSTALL_MIRROR:-}" ]]; then
      if has_cn_mirror_hint; then
        export UV_PYTHON_INSTALL_MIRROR="https://registry.npmmirror.com/-/binary/python-build-standalone"
      fi
    fi

    echo "[brainmu-mcp] Preparing standalone Python 3.12 inside ${UV_PYTHON_INSTALL_DIR}..."
    if ! uv python install --no-bin 3.12; then
      unset UV_PYTHON_INSTALL_MIRROR
      uv python install --no-bin 3.12
    fi
    MANAGED_PY="$(uv python find --managed-python --no-project 3.12)"
    if [[ "${MANAGED_PY}" != "${UV_PYTHON_INSTALL_DIR}"/* ]]; then
      echo "ERROR: Expected standalone Python inside ${UV_PYTHON_INSTALL_DIR}, got ${MANAGED_PY}" >&2
      exit 1
    fi

    echo "[brainmu-mcp] Creating fully isolated virtual environment at ${VENV_DIR}..."
    uv venv --clear --python "${MANAGED_PY}" "${VENV_DIR}"
    VENV_PY="${VENV_DIR}/bin/python"

    if [[ "${RESOLVED_TORCH_INDEX%/}" == "${CPU_INDEX_URL}" ]] && uv pip install --help | grep -- '--torch-backend' >/dev/null; then
      # Only resolve PyTorch packages against the CPU wheel index.
      echo "[brainmu-mcp] Installing dependencies with CPU-only PyTorch..."
      uv pip install --python "${VENV_PY}" --torch-backend cpu --default-index "${PYPI_DEFAULT_INDEX}" -e "${PROJECT_SPEC}"
    elif [[ -n "${RESOLVED_TORCH_INDEX}" ]]; then
      echo "[brainmu-mcp] Installing matched PyTorch + torchvision from ${RESOLVED_TORCH_INDEX}..."
      if ! uv pip install --python "${VENV_PY}" --index "${RESOLVED_TORCH_INDEX}" --default-index "${PYPI_DEFAULT_INDEX}" torch torchvision; then
        # Only retry the built-in mirror against the official wheel index.
        [[ "${RESOLVED_TORCH_INDEX}" == https://mirrors.nju.edu.cn/pytorch/whl/* ]] || exit 1
        _fallback_tag="${RESOLVED_TORCH_INDEX##*/}"
        RESOLVED_TORCH_INDEX="https://download.pytorch.org/whl/${_fallback_tag}"
        echo "[brainmu-mcp] Retrying PyTorch from ${RESOLVED_TORCH_INDEX}..."
        uv pip install --python "${VENV_PY}" --index "${RESOLVED_TORCH_INDEX}" --default-index "${PYPI_DEFAULT_INDEX}" torch torchvision
      fi
      "${VENV_PY}" -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > "${TMP_CONSTRAINTS}"
      uv pip install --python "${VENV_PY}" --index "${RESOLVED_TORCH_INDEX}" --default-index "${PYPI_DEFAULT_INDEX}" --index-strategy unsafe-best-match -c "${TMP_CONSTRAINTS}" -e "${PROJECT_SPEC}"
    else
      echo "[brainmu-mcp] Installing dependencies from the default index..."
      uv pip install --python "${VENV_PY}" --default-index "${PYPI_DEFAULT_INDEX}" -e "${PROJECT_SPEC}"
    fi
  else
    echo "[brainmu-mcp] uv not found; creating isolated venv with python3 at ${VENV_DIR}..."
    python3 -m venv --clear "${VENV_DIR}"
    VENV_PY="${VENV_DIR}/bin/python"
    "${VENV_PY}" -m pip install --upgrade pip setuptools wheel

    if [[ -n "${RESOLVED_TORCH_INDEX}" ]]; then
      echo "[brainmu-mcp] Installing matched PyTorch + torchvision from ${RESOLVED_TORCH_INDEX}..."
      "${VENV_PY}" -m pip install --index-url "${RESOLVED_TORCH_INDEX}" torch torchvision
      "${VENV_PY}" -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > "${TMP_CONSTRAINTS}"
      "${VENV_PY}" -m pip install --extra-index-url "${RESOLVED_TORCH_INDEX}" -c "${TMP_CONSTRAINTS}" -e "${PROJECT_SPEC}"
    else
      "${VENV_PY}" -m pip install -e "${PROJECT_SPEC}"
    fi
  fi

  chmod +x "${LAUNCHER}"
  # Normalize .python / .venv symlinks to relative paths so directory copies are cleanly relocatable.
  if [[ -d "${PROJECT_ROOT}/.python" ]]; then
    for _cand in "${PROJECT_ROOT}/.python"/cpython-3.12.*-*; do
      if [[ -d "${_cand}" && ! -L "${_cand}" && -x "${_cand}/bin/python3.12" ]]; then
        _py_name="$(basename "${_cand}")"
        if [[ -L "${PROJECT_ROOT}/.python/cpython-3.12-linux-x86_64-gnu" ]]; then
          ln -sfn "${_py_name}" "${PROJECT_ROOT}/.python/cpython-3.12-linux-x86_64-gnu"
        fi
        ln -sfn "../../.python/${_py_name}/bin/python3.12" "${VENV_DIR}/bin/python"
        break
      fi
    done
  fi
  is_healthy_isolated_venv || {
    echo "ERROR: Isolated environment self-check failed after installation." >&2
    exit 1
  }
fi

# Refresh outdated dependencies in place. A copied 0.1 installation can
# still have a separate tokenizer wheel.
VENV_PY="${VENV_DIR}/bin/python"
# Ignore build metadata in the working directory when checking the installed version.
read -r refresh old_tokenizer < <(
  "${VENV_PY}" -I - "${PROJECT_ROOT}" "${VISION}" <<'PYTHON'
import importlib.metadata as metadata
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

def satisfied(dep):
    req = Requirement(dep)
    if req.marker and not req.marker.evaluate():
        return True
    try:
        return req.specifier.contains(metadata.version(req.name), prereleases=True)
    except metadata.PackageNotFoundError:
        return False

spec = tomllib.loads((Path(sys.argv[1]) / "pyproject.toml").read_text())["project"]
deps = spec["dependencies"]
if sys.argv[2] == "1":
    deps += spec["optional-dependencies"]["vision"]
try:
    metadata.version("brainmu-tokenizer-v2")
except metadata.PackageNotFoundError:
    old_tokenizer = 0
else:
    old_tokenizer = 1
refresh = not satisfied(f"{spec['name']}=={spec['version']}") or not all(map(satisfied, deps))
print(int(refresh), old_tokenizer)
PYTHON
)
if command -v uv >/dev/null 2>&1; then
  pip_cmd=(uv pip install --python "${VENV_PY}")
  remove_cmd=(uv pip uninstall --python "${VENV_PY}")
else
  pip_cmd=("${VENV_PY}" -m pip install)
  remove_cmd=("${VENV_PY}" -m pip uninstall -y)
fi
if [[ "${refresh}" == 1 || "${old_tokenizer}" == 1 ]]; then
  "${pip_cmd[@]}" -e "${PROJECT_SPEC}"
  if [[ "${old_tokenizer}" == 1 ]]; then
    "${remove_cmd[@]}" brainmu-tokenizer-v2
  fi
fi
"${VENV_PY}" - "${PROJECT_ROOT}" "${VISION}" <<'PYTHON'
import sys
from pathlib import Path

from brainmu_mcp.server import mcp
from brainmu_tokenizer_v2 import __file__ as tokenizer, public_checkpoint

if sys.argv[2] == "1":
    import av, open_clip, sentencepiece, transformers

if not Path(tokenizer).resolve().is_relative_to((Path(sys.argv[1]) / "vendor/inference").resolve()):
    raise SystemExit("Unexpected tokenizer import. Rebuild with --reinstall.")
PYTHON

if [[ -n "${OLD_VENV_DIR}" ]]; then
  trap - EXIT
  rm -f "${TMP_CONSTRAINTS}"
  rm -rf "${OLD_VENV_DIR}"
  OLD_VENV_DIR=""
fi

if [[ "${REGISTER_CLIENTS}" -eq 1 ]]; then
  echo "[brainmu-mcp] Registering clients and installing the skill..."
  "${VENV_DIR}/bin/python" -m brainmu_mcp.server --register-clients --launcher "${LAUNCHER}" "${CLIENT_OPTIONS[@]}"
fi

echo "[brainmu-mcp] Setup complete."
echo "[brainmu-mcp] Launcher: ${LAUNCHER}"
