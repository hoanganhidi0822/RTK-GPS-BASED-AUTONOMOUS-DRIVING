"""SegFormer road segmentation adapter (HuggingFace transformers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import ModelLoadError
from rtkad.config.schema import SegmentationConfig
from rtkad.perception.adapters.torch_utils import import_torch, inference_context
from rtkad.perception.interfaces import ModelAdapter, SegmentationMask


class SegformerSegmenter(ModelAdapter):
    name = "segformer"

    def __init__(self, cfg: SegmentationConfig, model_dir: Path, device: str) -> None:
        super().__init__(device)
        self.cfg = cfg
        self.model_dir = model_dir
        self._model: Any = None
        self._extractor: Any = None
        self._torch: Any = None

    def _load(self) -> None:
        self._torch = import_torch()
        try:
            from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ModelLoadError("transformers is not installed") from exc
        if not self.model_dir.exists():
            raise ModelLoadError(f"segmentation model not found: {self.model_dir}")
        self._extractor = SegformerFeatureExtractor()
        self._model = (
            SegformerForSemanticSegmentation.from_pretrained(str(self.model_dir))
            .to(self.device)
            .eval()
        )

    def _run(self, image_rgb: NDArray[np.uint8]) -> SegmentationMask:
        import cv2

        torch = self._torch
        size = (self.cfg.input_width_px, self.cfg.input_height_px)
        image = cv2.resize(image_rgb, size) if image_rgb.shape[1::-1] != size else image_rgb
        with inference_context(self.device, fp16=False):
            pixels = self._extractor(image, return_tensors="pt").pixel_values.to(self.device)
            logits = self._model(pixels).logits
            logits = torch.nn.functional.interpolate(
                logits, size=image.shape[:2], mode="bilinear", align_corners=False
            )
            labels = torch.argmax(logits.squeeze(0), dim=0)
        return SegmentationMask(labels.cpu().numpy().astype(np.int64))

    def segment(self, image_rgb: NDArray[np.uint8]) -> SegmentationMask:
        return self._timed(self._run, image_rgb)

    def _warmup_once(self, image: NDArray[np.uint8]) -> None:
        self._run(image[:, :, ::-1].copy())
