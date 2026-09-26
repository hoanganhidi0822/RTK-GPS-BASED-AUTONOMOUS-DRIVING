"""Perception outputs.

Downstream modules only see these types; raw network outputs never leave
``rtkad.perception`` (see :mod:`rtkad.perception.interfaces`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from rtkad.msgs.base import Header


class ObjectClass(Enum):
    PEDESTRIAN = "pedestrian"
    CYCLIST = "cyclist"  # bicycles and motorcycles
    VEHICLE = "vehicle"  # cars, buses, trucks
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class DetectedObject:
    object_class: ObjectClass
    confidence: float  # detector score in [0, 1]
    x: float  # position in BASE_LINK: forward [m]
    y: float  # position in BASE_LINK: left [m]
    depth_m: float  # distance along the camera optical axis [m]
    bbox_px: tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax) in pixels
    track_id: int = -1  # -1 = not tracked


class CarSide(Enum):
    NONE = "none"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True, slots=True)
class RoadFollowingMeasurement:
    """Camera road-following measurement (used when RTK is unavailable).

    Image-space quantities from the road segmentation: the target column the vehicle should
    steer towards and the reference column of the vehicle centre.
    """

    target_px: float  # target column of the drivable corridor at ``row_px`` [px]
    reference_px: float  # image column corresponding to the vehicle centre line [px]
    row_px: int  # image row used for the measurement [px]
    is_intersection: bool  # road wider than the intersection threshold
    car_side: CarSide  # side with more vehicle pixels (lane choice heuristic)
    road_found: bool  # False if no road pixel was found on the measurement rows

    @property
    def error_px(self) -> float:
        """Positive = target is right of the vehicle centre [px]."""
        return self.target_px - self.reference_px


@dataclass(frozen=True, slots=True)
class LaneBoundary:
    """Lane boundary polyline in ``BASE_LINK`` [m] (not produced by the current models)."""

    points: NDArray[np.float64]
    side: CarSide
    confidence: float


@dataclass(frozen=True, slots=True)
class FreeSpace:
    """Drivable image region summary from segmentation: per sampled row, road extents [px]."""

    rows_px: NDArray[np.int64]
    left_px: NDArray[np.int64]  # -1 where no road pixel exists
    right_px: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class ModelDiagnostics:
    name: str
    device: str
    loaded: bool
    load_time_s: float
    warmup_time_s: float
    inference_count: int
    failure_count: int
    last_latency_s: float
    mean_latency_s: float
    last_error: str | None = None


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    """Everything the rest of the stack knows about the camera scene at one instant."""

    header: Header  # stamp = capture time of the processed frame (road measurement)
    frame_seq: int
    objects: tuple[DetectedObject, ...]
    objects_stamp: float  # capture time of the frame the objects were measured on [s]
    road_following: RoadFollowingMeasurement | None
    free_space: FreeSpace | None
    camera_ok: bool
    diagnostics: tuple[ModelDiagnostics, ...] = field(default_factory=tuple)
    processing_latency_s: float = 0.0  # capture -> publication [s]


@dataclass(frozen=True, slots=True)
class CameraFrame:
    header: Header  # stamp = capture time, frame CAMERA
    seq: int
    image: NDArray[np.uint8]  # H x W x 3, BGR, read-only
