"""Ultralytics YOLO detector adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import ModelLoadError
from rtkad.config.schema import DetectorConfig
from rtkad.perception.adapters.torch_utils import inference_context
from rtkad.perception.interfaces import Detections2D, ModelAdapter


def results_to_detections(results: Any) -> Detections2D:
    """Ultralytics ``Results`` list -> :class:`Detections2D` (one host copy for all boxes;
    the prototype called ``.cpu()`` per box and per attribute)."""
    boxes, classes, scores = [], [], []
    for r in results:
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        boxes.append(np.asarray(b.xyxy.cpu().numpy(), dtype=np.float32))
        classes.append(np.asarray(b.cls.cpu().numpy(), dtype=np.int64))
        scores.append(np.asarray(b.conf.cpu().numpy(), dtype=np.float32))
    if not boxes:
        return Detections2D.empty()
    return Detections2D(np.vstack(boxes), np.concatenate(classes), np.concatenate(scores))


class YoloDetector(ModelAdapter):
    name = "yolo"

    def __init__(self, cfg: DetectorConfig, weights: str, device: str, fp16: bool) -> None:
        super().__init__(device)
        self.cfg = cfg
        self.weights = weights
        self.fp16 = fp16
        self.classes = sorted(cfg.class_map)
        self._model: Any = None

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ModelLoadError("ultralytics is not installed") from exc
        try:
            self._model = YOLO(self.weights).to(self.device)
        except Exception as exc:  # pragma: no cover - depends on weights
            raise ModelLoadError(f"cannot load YOLO weights {self.weights}: {exc}") from exc

    def _run(self, image_bgr: NDArray[np.uint8]) -> Detections2D:
        with inference_context(self.device, self.fp16):
            results = self._model(
                image_bgr,
                verbose=False,
                device=self.device,
                classes=self.classes,
                conf=self.cfg.min_confidence,
            )
        return results_to_detections(results)

    def detect(self, image_bgr: NDArray[np.uint8]) -> Detections2D:
        return self._timed(self._run, image_bgr)

    def _warmup_once(self, image: NDArray[np.uint8]) -> None:
        self._run(image)
