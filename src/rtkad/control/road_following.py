"""PID on the camera road-following error (RTK-loss fallback)."""

from __future__ import annotations

import math

from rtkad.config.schema import RoadFollowingControlConfig


class RoadFollowingPid:
    """Prototype SegFormer PID: pixel error -> steering [deg, positive = RIGHT].

    Updated once per new measurement with the measurement time step. The integral is
    clamped to +-``integral_limit`` and reset when the raw output exceeds
    ``windup_reset_deg``; the output is clipped to +-``output_limit_deg`` and rounded to
    whole degrees as in the prototype.
    """

    def __init__(self, cfg: RoadFollowingControlConfig) -> None:
        self.cfg = cfg
        self.integral = 0.0
        self._prev_error: float | None = None
        self._prev_t: float | None = None
        self.output_deg = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self._prev_error = None
        self._prev_t = None
        self.output_deg = 0.0

    def update(self, error_px: float, t: float) -> float:
        c = self.cfg
        p = c.kp_deg_per_px * error_px
        i_term = d_term = 0.0
        if self._prev_t is not None and self._prev_error is not None and t > self._prev_t:
            dt = t - self._prev_t
            self.integral = min(
                max(self.integral + error_px * dt, -c.integral_limit), c.integral_limit
            )
            i_term = c.ki * self.integral
            d_term = c.kd * (error_px - self._prev_error) / dt
        angle = p + i_term + d_term
        if abs(angle) > c.windup_reset_deg:
            self.integral = 0.0
        angle = min(max(angle, -c.output_limit_deg), c.output_limit_deg)
        self._prev_error, self._prev_t = error_px, t
        self.output_deg = float(round(angle))
        return self.output_deg

    @staticmethod
    def to_vehicle_frame(steer_deg_right: float) -> float:
        """Right-positive degrees -> left-positive radians."""
        return -math.radians(steer_deg_right)
