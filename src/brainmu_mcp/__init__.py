"""brainµ MCP Server: neural & behavioral representation, QC, and multimodal probing for AI Agents."""
from __future__ import annotations

import os
import sys

if sys.version_info < (3, 12):
    raise RuntimeError("Brainμ MCP requires Python 3.12 or later. Run ./scripts/setup_env.sh --reinstall in a checkout.")

# Set OpenMP/MKL thread caps BEFORE importing torch/numpy so OpenMP pools are never resized mid-flight.
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("BRAINMU_CPU_THREADS", "8"))
os.environ.setdefault("MKL_NUM_THREADS", os.environ.get("BRAINMU_CPU_THREADS", "8"))
os.environ.setdefault("UCX_ERROR_SIGNALS", "")

__version__ = "0.5.1"
