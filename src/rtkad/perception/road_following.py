"""Road-following measurement from the road segmentation mask (pure numpy).

Port of the prototype heuristic (``OBSTACLES/Segformer/road_segmentation.py``) with the
pixel constants moved to :class:`~rtkad.config.schema.SegmentationConfig`:

* lane choice: if the lower image part contains more *car* pixels on one side, track a
  point at a fixed offset from the road edge on the other side, otherwise the road centre
  (the prototype also computed a lane centre from a 200 px lane width, but never used it);
* the road extent is read on ``measurement_row_px`` (fallback ``+fallback_row_offset_px``);
* an intersection is flagged when the road is wider than ``intersection_width_px`` on
  ``intersection_row_px``.
The PID that turns the pixel error into a steering angle lives in the controller.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rtkad.config.schema import SegmentationConfig
from rtkad.msgs.base import frozen_array
from rtkad.msgs.perception import CarSide, FreeSpace, RoadFollowingMeasurement

FREE_SPACE_ROW_STEP_PX = 20


def _road_columns(
    labels: NDArray[np.int64], row: int, road_class: int, fallback_offset: int
) -> NDArray[np.intp]:
    cols = np.flatnonzero(labels[row] == road_class)
    if len(cols) == 0 and row + fallback_offset < labels.shape[0]:
        cols = np.flatnonzero(labels[row + fallback_offset] == road_class)
    return cols


def car_side(labels: NDArray[np.int64], car_class: int, row_start: int) -> CarSide:
    region = labels[row_start:, :]
    half = labels.shape[1] // 2
    left = int(np.sum(region[:, :half] == car_class))
    right = int(np.sum(region[:, half:] == car_class))
    if right > left:
        return CarSide.RIGHT
    if left > right:
        return CarSide.LEFT
    return CarSide.NONE


def is_intersection(labels: NDArray[np.int64], row: int, width_px: int, road_class: int) -> bool:
    row = min(row, labels.shape[0] - 1)
    cols = np.flatnonzero(labels[row] == road_class)
    return len(cols) > 0 and int(cols[-1] - cols[0]) >= width_px


def free_space(labels: NDArray[np.int64], road_class: int) -> FreeSpace:
    rows = np.arange(0, labels.shape[0], FREE_SPACE_ROW_STEP_PX)
    left = np.full(len(rows), -1, dtype=np.int64)
    right = np.full(len(rows), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        cols = np.flatnonzero(labels[r] == road_class)
        if len(cols):
            left[i], right[i] = cols[0], cols[-1]
    return FreeSpace(
        frozen_array(rows, np.int64), frozen_array(left, np.int64), frozen_array(right, np.int64)
    )


def measure_road(labels: NDArray[np.int64], cfg: SegmentationConfig) -> RoadFollowingMeasurement:
    width = labels.shape[1]
    side = car_side(labels, cfg.car_class, cfg.car_side_row_start_px)
    crossing = is_intersection(
        labels, cfg.intersection_row_px, cfg.intersection_width_px, cfg.road_class
    )
    row = cfg.measurement_row_px
    cols = _road_columns(labels, row, cfg.road_class, cfg.fallback_row_offset_px)
    found = len(cols) > 0
    first = int(cols[0]) if found else 0
    last = int(cols[-1]) if found else 0
    if side is CarSide.RIGHT:  # more cars on the right -> follow the left road edge
        target = float(np.clip(first + cfg.left_edge_offset_px, 0, width - 1))
    elif side is CarSide.LEFT:  # more cars on the left -> follow the right road edge
        target = float(np.clip(last - cfg.right_edge_offset_px, 0, width - 1))
    else:
        centre = int(cols.mean()) if found else width // 2
        target = float(centre + cfg.center_offset_px)
    return RoadFollowingMeasurement(
        target_px=target,
        reference_px=cfg.reference_column_px,
        row_px=row,
        is_intersection=crossing,
        car_side=side,
        road_found=found,
    )
