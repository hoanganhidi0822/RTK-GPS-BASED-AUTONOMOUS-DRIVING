"""Depth Anything V2 adapter (vendored model code in ``OBSTACLES/depth_anything_v2``)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import ModelLoadError
from rtkad.config.schema import DepthConfig
from rtkad.perception.adapters.torch_utils import (
    enable_cuda_optimisations,
    ensure_import_root,
    import_torch,
    inference_context,
)
from rtkad.perception.interfaces import DepthMap, ModelAdapter

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class DepthAnythingEstimator(ModelAdapter):
    name = "depth_anything_v2"

    def __init__(
        self,
        cfg: DepthConfig,
        checkpoint: Path,
        code_root: Path,
        device: str,
        fp16: bool,
        compile_model: bool = False,
    ) -> None:
        super().__init__(device)
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.code_root = code_root
        self.fp16 = fp16
        self.compile_model = compile_model
        self._model: Any = None
        self._torch: Any = None

    def _load(self) -> None:
        torch = import_torch()
        self._torch = torch
        if not self.checkpoint.exists():
            raise ModelLoadError(f"depth checkpoint not found: {self.checkpoint}")
        ensure_import_root(self.code_root)
        try:
            dpt = importlib.import_module("OBSTACLES.depth_anything_v2.dpt")
        except ImportError as exc:
            raise ModelLoadError(f"cannot import Depth Anything V2 code: {exc}") from exc
        model = dpt.DepthAnythingV2(**MODEL_CONFIGS[self.cfg.encoder])
        state = torch.load(self.checkpoint, map_location=self.device)
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        if self.device == "cuda":
            enable_cuda_optimisations(torch)
            if self.compile_model:
                model = torch.compile(model, mode="max-autotune")
        self._model = model

    def _run(self, image_bgr: NDArray[np.uint8]) -> DepthMap:
        torch = self._torch
        with inference_context(self.device, self.fp16):
            tensor, (h, w) = self._model.image2tensor(image_bgr, self.cfg.input_size_px)
            tensor = tensor.to(self.device)  # vendored code picks CUDA whenever available
            depth = self._model.forward(tensor)
            depth = torch.nn.functional.interpolate(
                depth[:, None], (h, w), mode="bilinear", align_corners=True
            )[0, 0]
        return DepthMap(depth.float().cpu().numpy().astype(np.float32))

    def estimate(self, image_bgr: NDArray[np.uint8]) -> DepthMap:
        return self._timed(self._run, image_bgr)

    def _warmup_once(self, image: NDArray[np.uint8]) -> None:
        self._run(image)
