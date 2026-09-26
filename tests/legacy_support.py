"""Helpers to execute the *legacy* prototype code inside tests.

The legacy modules communicate through a global ``config`` module (``import config as cf``)
that is not part of the repository, and several of them use paths relative to the
repository root. These helpers provide a stub ``config`` module and import legacy files by
path so that their pure functions can be used as golden references for the new stack.

Only side-effect free legacy modules (numpy/math only) may be loaded this way.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_stub_config() -> None:
    if "config" not in sys.modules:
        sys.modules["config"] = types.ModuleType("config")


def load_legacy_module(relative_path: str, module_name: str) -> ModuleType:
    """Import a legacy file (path relative to the repository root) under ``module_name``."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    _ensure_stub_config()
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.append(root)
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / relative_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # The legacy tree tracks its __pycache__ directories in git: never rewrite them.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def legacy_frenet() -> ModuleType:
    """The legacy Frenet planner + pure pursuit module (numpy only)."""
    return load_legacy_module(
        "OPTIMAL_TRAJECTORY/frenet_optimal_trajectory.py", "legacy_frenet_optimal_trajectory"
    )


def legacy_spline() -> ModuleType:
    return load_legacy_module(
        "OPTIMAL_TRAJECTORY/CUBIC_PLANNER/cubic_spline_planner.py", "legacy_cubic_spline_planner"
    )


def legacy_stm32() -> ModuleType:
    """The legacy STM32 serial protocol module (requires pyserial)."""
    return load_legacy_module("CONTROLLER/utils/communication.py", "legacy_stm32_communication")
