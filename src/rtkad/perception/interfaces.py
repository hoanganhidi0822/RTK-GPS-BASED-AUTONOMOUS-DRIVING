"""Raw model outputs and the model adapter contract."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import ModelInferenceFailure
from rtkad.msgs.perception import ModelDiagnostics


@dataclass(frozen=True, slots=True)
class Detections2D:
    """Object detector output in image coordinates."""

    boxes_xyxy: NDArray[np.float32]  # (N, 4) [px]
    class_ids: NDArray[np.int64]  # (N,) detector class ids (COCO for YOLO)
    scores: NDArray[np.float32]  # (N,) confidence in [0, 1]

    def __post_init__(self) -> None:
        n = len(self.boxes_xyxy)
        if self.boxes_xyxy.shape != (n, 4) or len(self.class_ids) != n or len(self.scores) != n:
            raise ValueError("inconsistent detection arrays")

    @classmethod
    def empty(cls) -> Detections2D:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32))


@dataclass(frozen=True, slots=True)
class DepthMap:
    """Monocular relative *inverse* depth (disparity-like, larger = closer), H x W."""

    values: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SegmentationMask:
    """Per-pixel class labels, H x W."""

    labels: NDArray[np.int64]


RawModelOutput = Detections2D | DepthMap | SegmentationMask

P = ParamSpec("P")
R = TypeVar("R")


class ModelAdapter(ABC):
    """Lifecycle + diagnostics shared by all model adapters.

    Subclasses implement :meth:`_load` and their typed ``infer``-style method and wrap the
    network call with :meth:`_timed` so that latency and failures are always accounted for.
    """

    name = "model"

    def __init__(self, device: str) -> None:
        self.device = device
        self.loaded = False
        self.load_time_s = 0.0
        self.warmup_time_s = 0.0
        self._count = 0
        self._failures = 0
        self._last_latency = 0.0
        self._total_latency = 0.0
        self._last_error: str | None = None
        self._lock = threading.Lock()

    @abstractmethod
    def _load(self) -> None: ...

    def load(self) -> None:
        t0 = time.perf_counter()
        self._load()
        self.load_time_s = time.perf_counter() - t0
        self.loaded = True

    def warmup(self, image: NDArray[np.uint8], iterations: int) -> None:
        """Run a few inferences so CUDA kernels / autotuning happen before driving."""
        t0 = time.perf_counter()
        for _ in range(iterations):
            self._warmup_once(image)
        self.warmup_time_s = time.perf_counter() - t0

    @abstractmethod
    def _warmup_once(self, image: NDArray[np.uint8]) -> None: ...

    def _timed(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        if not self.loaded:
            raise ModelInferenceFailure(f"{self.name} used before load()")
        t0 = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:  # a failing network must not kill the perception thread
            with self._lock:
                self._failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            raise ModelInferenceFailure(f"{self.name} inference failed: {exc}") from exc
        dt = time.perf_counter() - t0
        with self._lock:
            self._count += 1
            self._last_latency = dt
            self._total_latency += dt
        return out

    def diagnostics(self) -> ModelDiagnostics:
        with self._lock:
            mean = self._total_latency / self._count if self._count else 0.0
            return ModelDiagnostics(
                self.name,
                self.device,
                self.loaded,
                self.load_time_s,
                self.warmup_time_s,
                self._count,
                self._failures,
                self._last_latency,
                mean,
                self._last_error,
            )
