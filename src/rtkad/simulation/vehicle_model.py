"""Kinematic bicycle model driven by STM32-level commands.

The throttle model is an assumption (no characterisation of the cart exists): steady-state
speed = ``speed_per_level_kmh * level`` for levels above ``level_deadband``, reached with a
first-order lag; the brake decelerates at ``brake_decel_mps2``. Steering follows the command
with a first-order lag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rtkad.common.geometry import normalize_angle
from rtkad.config.schema import SimulationConfig

INTEGRATION_STEP_S = 0.01


@dataclass
class VehicleTruth:
    t: float
    x: float  # rear-axle reference point, MAP [m]
    y: float
    yaw: float  # [rad]
    v: float  # [m/s]
    steer: float  # road-wheel angle, left + [rad]


class KinematicBicycle:
    def __init__(self, cfg: SimulationConfig, wheelbase_m: float, max_steer_rad: float) -> None:
        self.cfg = cfg
        self.wheelbase = wheelbase_m
        self.max_steer = max_steer_rad

    def target_speed(self, level: int) -> float:
        if level <= self.cfg.level_deadband:
            return 0.0
        return self.cfg.speed_per_level_kmh * level / 3.6

    def step(
        self, s: VehicleTruth, t_end: float, steer_cmd: float, level: int, brake: bool
    ) -> VehicleTruth:
        c = self.cfg
        x, y, yaw, v, delta, t = s.x, s.y, s.yaw, s.v, s.steer, s.t
        steer_cmd = min(max(steer_cmd, -self.max_steer), self.max_steer)
        v_target = 0.0 if brake else self.target_speed(level)
        while t < t_end - 1e-12:
            dt = min(INTEGRATION_STEP_S, t_end - t)
            delta += (steer_cmd - delta) * (1.0 - math.exp(-dt / c.steering_time_constant_s))
            if brake:
                v = max(0.0, v - c.brake_decel_mps2 * dt)
            else:
                v += (v_target - v) * (1.0 - math.exp(-dt / c.speed_time_constant_s))
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            yaw = normalize_angle(yaw + v / self.wheelbase * math.tan(delta) * dt)
            t += dt
        return VehicleTruth(t_end, x, y, yaw, v, delta)
