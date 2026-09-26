"""Geometric primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rtkad.common.geometry import SE2


@dataclass(frozen=True, slots=True)
class Pose2D:
    x: float  # [m]
    y: float  # [m]
    yaw: float  # [rad], counter-clockwise from the parent x axis

    def to_se2(self) -> SE2:
        return SE2(self.x, self.y, self.yaw)

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y)


@dataclass(frozen=True, slots=True)
class Pose3D:
    """Sensor mounting pose (child frame expressed in the parent frame)."""

    x: float = 0.0  # [m]
    y: float = 0.0  # [m]
    z: float = 0.0  # [m]
    roll: float = 0.0  # [rad]
    pitch: float = 0.0  # [rad]
    yaw: float = 0.0  # [rad]

    def planar(self) -> SE2:
        return SE2(self.x, self.y, self.yaw)


@dataclass(frozen=True, slots=True)
class Twist2D:
    vx: float = 0.0  # longitudinal velocity in the body frame [m/s]
    vy: float = 0.0  # lateral velocity in the body frame [m/s]
    wz: float = 0.0  # yaw rate [rad/s]


@dataclass(frozen=True, slots=True)
class Accel2D:
    ax: float = 0.0  # [m/s^2]
    ay: float = 0.0  # [m/s^2]
