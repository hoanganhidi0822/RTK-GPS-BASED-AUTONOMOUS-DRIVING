"""Detections + relative depth -> metric objects in BASE_LINK (pure numpy).

Distance model of the prototype (kept, documented as a heuristic): Depth Anything V2
outputs *relative* inverse depth; it is min-max normalised per frame to ``[0, 1]`` and the
camera-axis distance of an object is ``z = scale / median(normalised depth in the box)``.
This is not metrically consistent between frames (it depends on the per-frame min/max) and
should be replaced by a metric depth model or a ground-plane model; see the report.

Back-projection of the box centre ``(u, v)`` with the pinhole intrinsics:
``x_cam = (u - cx) / fx * z``; the camera optical frame is converted to BASE_LINK with the
camera mounting pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rtkad.common.frames import camera_to_base_link
from rtkad.common.geometry import SE2
from rtkad.config.schema import DepthConfig, DetectorConfig
from rtkad.msgs.perception import DetectedObject, ObjectClass
from rtkad.perception.interfaces import DepthMap, Detections2D

MIN_NORMALISED_DEPTH = 1e-3 / 65535.0  # prototype rejected medians <= 1e-3 on a 0..65535 scale


@dataclass(frozen=True, slots=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def normalise_depth(depth: DepthMap) -> NDArray[np.float64]:
    """Per-frame min-max normalisation to [0, 1] (prototype: same, scaled to 0..65535)."""
    d = depth.values.astype(np.float64)
    lo, hi = float(d.min()), float(d.max())
    if hi - lo <= 0.0:
        return np.zeros_like(d)
    out: NDArray[np.float64] = (d - lo) / (hi - lo)
    return out


def estimate_objects(
    detections: Detections2D,
    depth_normalised: NDArray[np.float64],
    intrinsics: Intrinsics,
    det_cfg: DetectorConfig,
    depth_cfg: DepthConfig,
    camera_in_base: SE2 | None = None,
) -> tuple[DetectedObject, ...]:
    h, w = depth_normalised.shape
    out: list[DetectedObject] = []
    for box, cls_id, score in zip(
        detections.boxes_xyxy, detections.class_ids, detections.scores, strict=True
    ):
        obj_class = det_cfg.class_map.get(int(cls_id))
        if obj_class is None or float(score) < det_cfg.min_confidence:
            continue
        xmin, ymin, xmax, ymax = (float(v) for v in box)
        bw, bh = xmax - xmin, ymax - ymin
        if not (det_cfg.min_box_px <= bw <= det_cfg.max_box_px):
            continue
        if not (det_cfg.min_box_px <= bh <= det_cfg.max_box_px):
            continue
        x0, y0 = max(int(xmin), 0), max(int(ymin), 0)
        x1, y1 = min(int(xmax), w), min(int(ymax), h)
        patch = depth_normalised[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        med = float(np.median(patch))
        if med <= MIN_NORMALISED_DEPTH:
            continue
        z = depth_cfg.scale_factor / med
        u, v = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
        x_cam = (u - intrinsics.cx) / intrinsics.fx * z
        y_cam = (v - intrinsics.cy) / intrinsics.fy * z
        if not (z < depth_cfg.max_depth_m and abs(x_cam) <= depth_cfg.max_lateral_m):
            continue
        bx, by = camera_to_base_link([[x_cam, y_cam, z]], camera_in_base)[0]
        out.append(
            DetectedObject(
                obj_class, float(score), float(bx), float(by), z, (xmin, ymin, xmax, ymax)
            )
        )
    return tuple(out)


def pedestrians(objects: tuple[DetectedObject, ...]) -> tuple[DetectedObject, ...]:
    return tuple(o for o in objects if o.object_class is ObjectClass.PEDESTRIAN)
