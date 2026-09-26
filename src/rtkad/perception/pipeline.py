"""Camera frame -> PerceptionResult (single-threaded core, used by the service)."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import ModelInferenceFailure
from rtkad.common.frames import FrameId
from rtkad.common.geometry import SE2
from rtkad.common.log import Throttle, get_logger
from rtkad.config.schema import PerceptionConfig
from rtkad.msgs.base import Header
from rtkad.msgs.perception import (
    CameraFrame,
    DetectedObject,
    FreeSpace,
    ModelDiagnostics,
    PerceptionResult,
    RoadFollowingMeasurement,
)
from rtkad.perception.interfaces import DepthMap, Detections2D, SegmentationMask
from rtkad.perception.postprocess import Intrinsics, estimate_objects, normalise_depth
from rtkad.perception.road_following import free_space, measure_road
from rtkad.perception.scheduler import InferenceScheduler

log = get_logger(__name__)


class Detector(Protocol):
    def detect(self, image_bgr: NDArray[np.uint8]) -> Detections2D: ...
    def diagnostics(self) -> ModelDiagnostics: ...


class DepthEstimator(Protocol):
    def estimate(self, image_bgr: NDArray[np.uint8]) -> DepthMap: ...
    def diagnostics(self) -> ModelDiagnostics: ...


class RoadSegmenter(Protocol):
    def segment(self, image_rgb: NDArray[np.uint8]) -> SegmentationMask: ...
    def diagnostics(self) -> ModelDiagnostics: ...


class PerceptionPipeline:
    def __init__(
        self,
        cfg: PerceptionConfig,
        intrinsics: Intrinsics,
        detector: Detector | None,
        depth: DepthEstimator | None,
        segmenter: RoadSegmenter | None,
        camera_in_base: SE2 | None = None,
    ) -> None:
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.detector = detector
        self.depth = depth
        self.segmenter = segmenter
        self.camera_in_base = camera_in_base
        self.scheduler = InferenceScheduler(cfg.scheduler, segmenter is not None)
        self._objects: tuple[DetectedObject, ...] = ()
        self._objects_stamp: float | None = None
        self._objects_seq = -1
        self._road: RoadFollowingMeasurement | None = None
        self._free: FreeSpace | None = None
        self._throttle = Throttle(5.0)

    def process(self, frame: CameraFrame, road_following: bool) -> PerceptionResult:
        t0 = time.perf_counter()
        plan = self.scheduler.next(road_following)
        if plan.detect and self.detector is not None and self.depth is not None:
            try:
                dets = self.detector.detect(frame.image)
                depth = normalise_depth(self.depth.estimate(frame.image))
                self._objects = estimate_objects(
                    dets,
                    depth,
                    self.intrinsics,
                    self.cfg.detector,
                    self.cfg.depth,
                    self.camera_in_base,
                )
                self._objects_stamp = frame.header.stamp
                self._objects_seq = frame.seq
            except ModelInferenceFailure as exc:
                if self._throttle.ready("detect")[0]:
                    log.error("%s", exc)
        if not road_following:
            self._road, self._free = None, None
        elif plan.segment and self.segmenter is not None:
            try:
                rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
                mask = self.segmenter.segment(rgb)
                self._road = measure_road(mask.labels, self.cfg.segmentation)
                self._free = free_space(mask.labels, self.cfg.segmentation.road_class)
            except ModelInferenceFailure as exc:
                self._road = None
                if self._throttle.ready("segment")[0]:
                    log.error("%s", exc)

        diagnostics = tuple(
            m.diagnostics() for m in (self.detector, self.depth, self.segmenter) if m is not None
        )
        # Objects keep the stamp of the frame they were measured on (possibly older than
        # this frame because detection does not run on every frame).
        objects_stamp = (
            self._objects_stamp if self._objects_stamp is not None else frame.header.stamp
        )
        return PerceptionResult(
            header=Header(frame.header.stamp, FrameId.BASE_LINK, frame.seq),
            frame_seq=frame.seq,
            objects=self._objects,
            objects_stamp=objects_stamp,
            road_following=self._road,
            free_space=self._free,
            camera_ok=True,
            diagnostics=diagnostics,
            processing_latency_s=time.perf_counter() - t0,
        )
