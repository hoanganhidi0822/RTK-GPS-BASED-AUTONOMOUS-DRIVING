"""Torch helpers shared by the adapters."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

from rtkad.common.errors import ModelLoadError


def import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ModelLoadError("torch is not installed (pip install rtkad[perception])") from exc
    return torch


def select_device(preference: str) -> str:
    """``auto`` -> ``cuda`` if available else ``cpu``; ``cuda`` fails loudly if unavailable."""
    torch = import_torch()
    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if preference == "cuda":
        raise ModelLoadError("perception.device=cuda but CUDA is not available")
    return "cpu"


def inference_context(device: str, fp16: bool) -> Any:
    """``no_grad`` + (CUDA only) autocast."""
    torch = import_torch()
    stack = contextlib.ExitStack()
    stack.enter_context(torch.no_grad())
    if fp16 and device == "cuda":
        stack.enter_context(torch.autocast("cuda"))
    return stack


def enable_cuda_optimisations(torch: Any) -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def ensure_import_root(root: Path) -> None:
    """Make vendored model code (e.g. ``OBSTACLES/depth_anything_v2``) importable."""
    r = str(root)
    if r not in sys.path:
        sys.path.append(r)
