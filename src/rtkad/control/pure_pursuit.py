"""Pure pursuit lateral controller (vehicle frame: positive steering = left)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rtkad.common.geometry import normalize_angle, segment_circle_intersection


@dataclass(frozen=True, slots=True)
class PurePursuitResult:
    steering_rad: float  # road-wheel angle, positive = left [rad]
    lookahead_x: float  # [m]
    lookahead_y: float  # [m]
    lookahead_distance_m: float  # actual distance vehicle -> lookahead point [m]
    alpha_rad: float  # bearing of the lookahead point relative to the heading [rad]
    on_path: bool  # False if the circle did not intersect the path (end point used)


class PurePursuit:
    """``delta = atan(2 L sin(alpha) / Ld)``.

    The lookahead point is the first intersection of the circle of radius ``Ld`` around the
    vehicle with the path, searched segment by segment from the path start using the
    parametric segment/circle intersection (the prototype used ``y = a x + b`` and skipped
    vertical segments). If a segment crosses the circle twice, the point further along the
    path is used. If there is no intersection, the path end is tracked.
    """

    def __init__(
        self,
        lookahead_m: float,
        wheelbase_m: float,
        max_steer_rad: float,
        use_actual_distance: bool = False,
    ) -> None:
        self.lookahead_m = lookahead_m
        self.wheelbase_m = wheelbase_m
        self.max_steer_rad = max_steer_rad
        self.use_actual_distance = use_actual_distance

    def lookahead_point(
        self, x: float, y: float, path_xy: NDArray[np.float64]
    ) -> tuple[float, float, bool]:
        for i in range(len(path_xy) - 1):
            p0 = (float(path_xy[i, 0]), float(path_xy[i, 1]))
            p1 = (float(path_xy[i + 1, 0]), float(path_xy[i + 1, 1]))
            ts = segment_circle_intersection(p0, p1, (x, y), self.lookahead_m)
            if ts:
                t = ts[-1]
                return p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), True
        return float(path_xy[-1, 0]), float(path_xy[-1, 1]), False

    def compute(
        self, x: float, y: float, yaw: float, path_xy: NDArray[np.float64]
    ) -> PurePursuitResult:
        if len(path_xy) < 2:
            raise ValueError("pure pursuit needs a path with at least 2 points")
        lx, ly, found = self.lookahead_point(x, y, path_xy)
        alpha = normalize_angle(math.atan2(ly - y, lx - x) - yaw)
        dist = math.hypot(lx - x, ly - y)
        ld = dist if self.use_actual_distance and dist > 1e-6 else self.lookahead_m
        delta = math.atan2(2.0 * self.wheelbase_m * math.sin(alpha), ld)
        delta = min(max(delta, -self.max_steer_rad), self.max_steer_rad)
        return PurePursuitResult(delta, lx, ly, dist, alpha, found)
