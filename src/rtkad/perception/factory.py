"""Builds the perception pipeline (models) from the configuration."""

from __future__ import annotations

from rtkad.common.geometry import SE2
from rtkad.common.log import get_logger
from rtkad.config.schema import IntrinsicsSource, StackConfig
from rtkad.perception.pipeline import PerceptionPipeline
from rtkad.perception.postprocess import Intrinsics

log = get_logger(__name__)


def intrinsics_from_config(cfg: StackConfig) -> Intrinsics:
    ic = cfg.perception.intrinsics
    if ic.source is IntrinsicsSource.CALIBRATION_FILE:
        import numpy as np

        k = np.loadtxt(cfg.resolve(cfg.perception.camera.camera_matrix_file))
        return Intrinsics(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
    return Intrinsics(ic.fx_px, ic.fy_px, ic.cx_px, ic.cy_px)


def build_pipeline(cfg: StackConfig) -> PerceptionPipeline | None:
    """Load and warm up the configured models (fails fast with ModelLoadError)."""
    pc = cfg.perception
    if pc.backend == "none":
        return None
    import math

    from rtkad.perception.adapters.depth_anything import DepthAnythingEstimator
    from rtkad.perception.adapters.segformer import SegformerSegmenter
    from rtkad.perception.adapters.torch_utils import select_device
    from rtkad.perception.adapters.yolo import YoloDetector

    device = select_device(pc.device)
    log.info("perception device: %s", device)
    detector = depth = segmenter = None
    if pc.detector.enabled:
        detector = YoloDetector(pc.detector, pc.detector.weights, device, pc.fp16_autocast)
    if pc.depth.enabled:
        depth = DepthAnythingEstimator(
            pc.depth,
            cfg.resolve(pc.depth.checkpoint),
            cfg.base_dir,
            device,
            pc.fp16_autocast,
            pc.torch_compile,
        )
    if pc.segmentation.enabled:
        segmenter = SegformerSegmenter(
            pc.segmentation, cfg.resolve(pc.segmentation.model_dir), device
        )
    for model in (detector, depth, segmenter):
        if model is not None:
            model.load()
            log.info("model %s loaded in %.1fs", model.name, model.load_time_s)
    mount = cfg.vehicle.camera
    return PerceptionPipeline(
        pc,
        intrinsics_from_config(cfg),
        detector,
        depth,
        segmenter,
        SE2(mount.x_m, mount.y_m, math.radians(mount.yaw_deg)),
    )
