"""Trajectory validation before a trajectory is handed to the controller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rtkad.msgs.planning import Trajectory

MAX_POINT_STEP_M = 5.0  # larger jumps between consecutive points are invalid [m]
MAX_HEADING_STEP_RAD = math.radians(90.0)  # direction reversal between points
MAX_START_OFFSET_M = 5.0  # first point must be this close to the vehicle [m]


@dataclass(frozen=True, slots=True)
class ValidationResult:
    ok: bool
    violations: tuple[str, ...]


def validate_trajectory(
    traj: Trajectory, vehicle_xy: tuple[float, float], max_speed_mps: float
) -> ValidationResult:
    v: list[str] = []
    if len(traj) < 2:
        return ValidationResult(False, ("fewer than 2 points",))
    arrays = (traj.x, traj.y, traj.yaw, traj.v, traj.kappa)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        v.append("non-finite values")
    step = np.hypot(np.diff(traj.x), np.diff(traj.y))
    if np.any(step > MAX_POINT_STEP_M):
        v.append(f"point spacing up to {step.max():.1f} m")
    dyaw = np.abs((np.diff(traj.yaw[:-1]) + np.pi) % (2 * np.pi) - np.pi)
    if len(dyaw) and float(dyaw.max()) > MAX_HEADING_STEP_RAD:
        v.append("heading reversal")
    if float(np.max(traj.v)) > max_speed_mps + 1e-6:
        v.append(f"speed {float(np.max(traj.v)):.2f} m/s above limit")
    d0 = math.hypot(float(traj.x[0]) - vehicle_xy[0], float(traj.y[0]) - vehicle_xy[1])
    if d0 > MAX_START_OFFSET_M:
        v.append(f"starts {d0:.1f} m away from the vehicle")
    return ValidationResult(not v, tuple(v))
