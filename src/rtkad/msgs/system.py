"""System-level state, operator commands and safety status."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rtkad.msgs.base import Header


class SystemState(Enum):
    INITIALIZING = "INITIALIZING"  # drivers/map loading, waiting for first localization
    IDLE = "IDLE"  # localized, no destination
    ROUTING = "ROUTING"  # global route being computed
    READY = "READY"  # route available, waiting for START
    TRACKING = "TRACKING"  # autonomous driving, nominal
    DEGRADED = "DEGRADED"  # autonomous driving with RTK lost (camera road following)
    SAFETY_STOP = "SAFETY_STOP"  # holding still because of a sensor fault; auto-resumes
    REPLANNING = "REPLANNING"  # no feasible trajectory; braking and retrying
    PAUSED = "PAUSED"  # stopped by the operator
    COMPLETED = "COMPLETED"  # destination reached
    EMERGENCY_STOP = "EMERGENCY_STOP"  # latched; requires RESET_EMERGENCY
    FAILED = "FAILED"  # fatal error; requires restart

    @property
    def engaged(self) -> bool:
        """True while the autonomy owns the vehicle motion."""
        return self in _ENGAGED

    @property
    def driving(self) -> bool:
        """True while the vehicle is allowed to move autonomously."""
        return self in (SystemState.TRACKING, SystemState.DEGRADED)


_ENGAGED = frozenset(
    {
        SystemState.TRACKING,
        SystemState.DEGRADED,
        SystemState.SAFETY_STOP,
        SystemState.REPLANNING,
        SystemState.PAUSED,
    }
)


class CommandType(Enum):
    START_AUTONOMOUS = "START_AUTONOMOUS"
    STOP_AUTONOMOUS = "STOP_AUTONOMOUS"
    PAUSE = "PAUSE"
    RESUME = "RESUME"
    SET_DESTINATION = "SET_DESTINATION"
    SET_PARKING_TARGET = "SET_PARKING_TARGET"
    CHANGE_MODE = "CHANGE_MODE"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    RESET_EMERGENCY = "RESET_EMERGENCY"
    SHUTDOWN = "SHUTDOWN"


@dataclass(frozen=True, slots=True)
class Command:
    """An operator request, produced by any HMI adapter (GUI, keyboard, voice, CLI)."""

    type: CommandType
    stamp: float  # [s] monotonic
    source: str  # which HMI produced it (for logs)
    destination: str | None = None  # SET_DESTINATION: destination key from the map
    parking_slot: str | None = None  # SET_PARKING_TARGET: parking slot id
    mode: str | None = None  # CHANGE_MODE: e.g. "auto_engage" / "manual_engage"


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    """Health summary computed by the safety monitor every cycle."""

    header: Header
    localization_ok: bool  # fresh RTK-grade localization
    localization_available: bool  # any fresh localization (possibly degraded)
    use_road_following: bool  # RTK lost long enough -> camera fallback (with hysteresis)
    perception_ok: bool
    actuator_ok: bool
    faults: tuple[str, ...] = ()  # active fault codes (human readable)

    @property
    def must_stop(self) -> bool:
        return not (self.localization_available and self.perception_ok and self.actuator_ok)


@dataclass(frozen=True, slots=True)
class SystemStatus:
    header: Header
    state: SystemState
    previous_state: SystemState
    reason: str  # why the last transition happened
    destination: str | None
    state_since: float  # [s] monotonic stamp of the last transition
    operator_message: str = ""  # short text for the HMI


@dataclass(frozen=True, slots=True)
class Event:
    """Notable occurrence for HMI/audio/logging (e.g. collision warning, goal reached)."""

    stamp: float
    name: str
    detail: str = ""
