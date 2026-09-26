"""Controller outputs and actuator-level commands."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rtkad.msgs.base import Header
from rtkad.msgs.planning import LateralSource, LongitudinalMode


class ControllerStatus(Enum):
    OK = "ok"
    FALLBACK_ROAD_FOLLOWING = "fallback_road_following"
    STOPPING = "stopping"  # a stop was requested by the decision layer / system
    NO_TRAJECTORY = "no_trajectory"
    TRAJECTORY_STALE = "trajectory_stale"
    LOCALIZATION_STALE = "localization_stale"
    DISENGAGED = "disengaged"


@dataclass(frozen=True, slots=True)
class ControllerDebug:
    lookahead_x: float = float("nan")  # [m] MAP
    lookahead_y: float = float("nan")  # [m] MAP
    lookahead_distance_m: float = float("nan")
    alpha_rad: float = float("nan")  # angle between heading and lookahead direction
    cross_track_error_m: float = float("nan")  # positive = vehicle left of trajectory
    heading_error_rad: float = float("nan")
    raw_steer_rad: float = float("nan")  # before filtering
    road_following_error_px: float = float("nan")
    trajectory_age_s: float = float("nan")


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Physical command in vehicle units (independent of the actuator protocol)."""

    header: Header
    steering_angle_rad: float  # road-wheel angle, positive = left [rad]
    target_speed_mps: float  # informational speed target [m/s]
    speed_level: int  # longitudinal actuator level (open-loop throttle), 0..max
    brake: bool
    status: ControllerStatus
    longitudinal_mode: LongitudinalMode
    lateral_source: LateralSource
    debug: ControllerDebug


@dataclass(frozen=True, slots=True)
class ActuatorCommand:
    """Command in the units of the STM32 protocol."""

    header: Header
    steer_deg: int  # STM32 convention: positive = RIGHT [deg]
    speed_level: int  # 0..10
    brake: bool


@dataclass(frozen=True, slots=True)
class ActuatorStatus:
    header: Header
    connected: bool
    port: str | None
    frames_sent: int
    write_errors: int
    last_error: str | None = None
    last_command: ActuatorCommand | None = None
