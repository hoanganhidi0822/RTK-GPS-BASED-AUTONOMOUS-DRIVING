"""Global route (lane sequence + reference polyline)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rtkad.msgs.base import Header


@dataclass(frozen=True, slots=True)
class RouteSegment:
    lane_id: str
    s_start: float  # start arc length on the lane [m]
    s_end: float  # end arc length on the lane [m]

    @property
    def length(self) -> float:
        return self.s_end - self.s_start


@dataclass(frozen=True, slots=True)
class Route:
    header: Header  # frame MAP
    destination: str
    segments: tuple[RouteSegment, ...]
    points: NDArray[np.float64]  # (N, 2) reference polyline in MAP [m], read-only
    approximate_goal: bool = False  # goal snapped to the nearest reachable lane end
    warnings: tuple[str, ...] = ()

    @property
    def goal_xy(self) -> tuple[float, float]:
        return float(self.points[-1, 0]), float(self.points[-1, 1])

    @property
    def length_m(self) -> float:
        d = np.diff(self.points, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())
