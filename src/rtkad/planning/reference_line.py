"""Smooth reference line built from the route polyline, with Frenet conversions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rtkad.common.geometry import polyline_arc_length, project_to_polyline
from rtkad.common.spline import CubicSpline2D

SAMPLE_SPACING_M = 0.1  # dense sampling used for projection (prototype resolution) [m]


@dataclass(frozen=True, slots=True)
class FrenetProjection:
    s: float  # arc length on the reference line [m]
    d: float  # signed lateral offset, positive = left [m]
    x_ref: float
    y_ref: float
    yaw_ref: float
    kappa_ref: float


class ReferenceLine:
    """Natural cubic spline through the route points + a dense polyline for projection."""

    def __init__(self, points: NDArray[np.float64]) -> None:
        if len(points) < 2:
            raise ValueError("reference line needs at least 2 points")
        self.spline = CubicSpline2D(points[:, 0], points[:, 1])
        self.length = self.spline.length
        s = np.arange(0.0, self.length, SAMPLE_SPACING_M)
        x, y = self.spline.position(s)
        self.samples_s = s
        self.samples_xy = np.column_stack((x, y))
        # arc length of the dense polyline differs slightly from the spline parameter
        self._poly_s = polyline_arc_length(self.samples_xy)

    def project(
        self, x: float, y: float, s_hint: float | None = None, window: float | None = None
    ) -> FrenetProjection:
        proj = project_to_polyline(
            self.samples_xy,
            self._poly_s,
            (x, y),
            s_hint=(
                None if s_hint is None else float(np.interp(s_hint, self.samples_s, self._poly_s))
            ),
            window=window,
        )
        s = float(np.interp(proj.s, self._poly_s, self.samples_s))
        xr, yr = self.spline.position(s)
        return FrenetProjection(
            s,
            proj.lateral,
            float(xr),
            float(yr),
            float(self.spline.yaw(s)),
            float(self.spline.curvature(s)),
        )

    def frenet_to_cartesian(
        self, s: NDArray[np.float64], d: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Vectorised (s, d) -> (x, y); NaN where ``s`` is beyond the reference line."""
        xr, yr = self.spline.position(s)
        yaw = self.spline.yaw(s)
        return xr - d * np.sin(yaw), yr + d * np.cos(yaw)

    def point(self, s: float) -> tuple[float, float]:
        x, y = self.spline.position(min(max(s, 0.0), self.length))
        return float(x), float(y)

    def distance_to_end(self, s: float) -> float:
        return max(0.0, self.length - s)

    def heading(self, s: float) -> float:
        return float(self.spline.yaw(min(max(s, 0.0), self.length)))

    @staticmethod
    def lateral_sign(yaw_ref: float, dx: float, dy: float) -> float:
        return math.copysign(1.0, -math.sin(yaw_ref) * dx + math.cos(yaw_ref) * dy)
