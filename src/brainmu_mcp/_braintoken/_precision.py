"""Temporarily select IEEE float32 math for inference."""

from contextlib import contextmanager
from threading import RLock

import torch

_LOCK = RLock()


@contextmanager
def strict_fp32():
    """Serialize changes to global precision flags and restore them on exit."""
    with _LOCK, torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
        matmul = torch.backends.cuda.matmul
        cudnn = torch.backends.cudnn
        if hasattr(matmul, "fp32_precision") and hasattr(cudnn, "conv"):
            saved = matmul.fp32_precision, cudnn.conv.fp32_precision
            try:
                matmul.fp32_precision = "ieee"
                cudnn.conv.fp32_precision = "ieee"
                yield
            finally:
                matmul.fp32_precision, cudnn.conv.fp32_precision = saved
        else:
            # PyTorch before the per-operation precision controls.
            mode = torch.get_float32_matmul_precision()
            previous = cudnn.allow_tf32
            try:
                torch.set_float32_matmul_precision("highest")
                cudnn.allow_tf32 = False
                yield
            finally:
                torch.set_float32_matmul_precision(mode)
                cudnn.allow_tf32 = previous
