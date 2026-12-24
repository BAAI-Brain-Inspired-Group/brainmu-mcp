#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Strictly isolate from host Python packages and host PyTorch shared libraries
# while preserving CUDA driver / compat libraries in LD_LIBRARY_PATH.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export BRAINMU_PROJECT_ROOT="${PROJECT_ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export UCX_ERROR_SIGNALS=""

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

VENV_DIR="${PROJECT_ROOT}/.venv"
PY_BIN="${VENV_DIR}/bin/python"
if [[ ! -x "${PY_BIN}" || ! -f "${VENV_DIR}/pyvenv.cfg" ]]; then
  echo "ERROR: brainmu-mcp isolated environment not found at ${VENV_DIR}" >&2
  echo "Run one-step setup first: ${PROJECT_ROOT}/scripts/setup_env.sh" >&2
  exit 1
fi

# Guard against running a copied/moved .venv before relocating its internal paths.
if [[ -d "${PROJECT_ROOT}/.python" ]]; then
  _cfg_home="$(grep -E '^home[[:space:]]*=' "${VENV_DIR}/pyvenv.cfg" | head -n 1 | cut -d= -f2- | xargs || true)"
  if [[ -n "${_cfg_home}" && "${_cfg_home}" != "${PROJECT_ROOT}/.python/"* ]]; then
    echo "ERROR: ${VENV_DIR} was copied or moved from another path (${_cfg_home})." >&2
    echo "Run ${PROJECT_ROOT}/scripts/setup_env.sh once to relocate it in place (no re-download needed)." >&2
    exit 1
  fi
fi

exec "${PY_BIN}" -m brainmu_mcp.server --transport stdio "$@"
