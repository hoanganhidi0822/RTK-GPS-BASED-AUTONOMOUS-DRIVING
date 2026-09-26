"""Planner inputs/outputs: trajectories, behaviour decisions, status and debug info."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from rtkad.msgs.base import Header, frozen_array


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    x: float  # [m] MAP
    y: float  # [m] MAP
    yaw: float  # [rad]
    s: float  # arc length from the first point [m]
    v: float  # planned speed [m/s]
    a: float  # planned acceleration [m/s^2]
    kappa: float  # curvature [1/m], positive = left
    t: float  # time from the trajectory start [s]


@dataclass(frozen=True, slots=True)
class Trajectory:
    """Time-parameterised path in the ``MAP`` frame (structure of read-only arrays)."""

    header: Header  # stamp = vehicle state stamp the trajectory was planned from
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    yaw: NDArray[np.float64]
    s: NDArray[np.float64]
    v: NDArray[np.float64]
    a: NDArray[np.float64]
    kappa: NDArray[np.float64]
    t: NDArray[np.float64]

    @classmethod
    def from_arrays(
        cls,
        header: Header,
        *,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        yaw: NDArray[np.float64],
        s: NDArray[np.float64],
        v: NDArray[np.float64],
        a: NDArray[np.float64],
        kappa: NDArray[np.float64],
        t: NDArray[np.float64],
    ) -> Trajectory:
        n = len(x)
        for name, arr in (("y", y), ("yaw", yaw), ("s", s), ("v", v), ("a", a), ("k", kappa)):
            if len(arr) != n:
                raise ValueError(f"trajectory field {name} has {len(arr)} samples, expected {n}")
        if len(t) != n:
            raise ValueError("trajectory time vector length mismatch")
        return cls(
            header,
            frozen_array(x),
            frozen_array(y),
            frozen_array(yaw),
            frozen_array(s),
            frozen_array(v),
            frozen_array(a),
            frozen_array(kappa),
            frozen_array(t),
        )

    def __len__(self) -> int:
        return len(self.x)

    def point(self, i: int) -> TrajectoryPoint:
        return TrajectoryPoint(
            float(self.x[i]),
            float(self.y[i]),
            float(self.yaw[i]),
            float(self.s[i]),
            float(self.v[i]),
            float(self.a[i]),
            float(self.kappa[i]),
            float(self.t[i]),
        )

    def points(self) -> Iterator[TrajectoryPoint]:
        for i in range(len(self)):
            yield self.point(i)

    def xy(self) -> NDArray[np.float64]:
        return np.column_stack((self.x, self.y))


class PlannerStatus(Enum):
    OK = "ok"
    NO_FEASIBLE_CANDIDATE = "no_feasible_candidate"  # every candidate violated a constraint
    NO_ROUTE = "no_route"  # no reference line to plan along
    LOCALIZATION_UNAVAILABLE = "localization_unavailable"
    INVALID_OUTPUT = "invalid_output"  # best candidate failed trajectory validation
    DISABLED = "disabled"  # system not engaged
    ERROR = "error"  # unexpected exception


class LongitudinalMode(Enum):
    """Longitudinal behaviour decided by the decision layer."""

    DISENGAGED = "disengaged"  # autonomy not in control: throttle 0, brake released
    CRUISE = "cruise"
    GOAL_APPROACH = "goal_approach"  # slowing down towards the destination
    HAZARD_SLOW = "hazard_slow"  # object inside the hazard zone
    YIELD_STOP = "yield_stop"  # pedestrian inside the danger zone (prototype soft stop)
    STOP = "stop"  # safety stop because of a sensor fault (prototype soft stop)
    HOLD = "hold"  # braking standstill: goal reached, paused, replanning
    EMERGENCY_STOP = "emergency_stop"  # braking stop, latched by the system manager


class LateralSource(Enum):
    TRAJECTORY = "trajectory"  # pure pursuit on the planned trajectory (RTK available)
    ROAD_FOLLOWING = "road_following"  # camera segmentation fallback (RTK lost)
    HOLD = "hold"  # keep wheels straight / last command while stopped


@dataclass(frozen=True, slots=True)
class BehaviorDecision:
    longitudinal: LongitudinalMode
    lateral: LateralSource
    target_speed_mps: float  # speed the behaviour layer asks for [m/s]
    reasons: tuple[str, ...] = ()
    distance_to_goal_m: float = float("inf")
    goal_reached: bool = False
    hazard_count: int = 0
    pedestrian_in_danger_zone: bool = False
    road_following_fallback: bool = False  # RTK lost: camera road-following speed regime
    at_intersection: bool = False  # road segmentation reports an intersection
    resumed: bool = False  # True on the cycle a yield stop was released


@dataclass(frozen=True, slots=True)
class FrenetState:
    s: float  # arc length along the reference line [m]
    d: float  # lateral offset, positive = left [m]
    d_d: float  # lateral velocity [m/s]
    d_dd: float  # lateral acceleration [m/s^2]


@dataclass(frozen=True, slots=True)
class PlannerDebugInfo:
    """Structured debug data for visualization and offline analysis."""

    planning_time_s: float = 0.0
    num_candidates: int = 0
    num_feasible: int = 0
    rejected: dict[str, int] = field(default_factory=dict)  # reason -> count
    best_cost: float = float("nan")
    best_offset_m: float = float("nan")
    candidates_xy: tuple[NDArray[np.float64], ...] = ()  # subset of candidate paths (MAP)
    obstacles_xy: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))
    frenet_state: FrenetState | None = None
    reference_s_range: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class PlannerOutput:
    header: Header
    status: PlannerStatus
    trajectory: Trajectory | None
    decision: BehaviorDecision
    debug: PlannerDebugInfo
    consecutive_failures: int = 0
