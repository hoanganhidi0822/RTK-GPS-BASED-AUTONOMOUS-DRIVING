"""Error hierarchy of the stack.

Every error carries a :class:`Severity` that tells the runtime how to react:

* ``RECOVERABLE`` – the current request failed but the module stays healthy
  (e.g. a routing request to an unknown destination).
* ``TEMPORARY`` – a transient failure; the module retries on the next cycle and the safety
  monitor decides whether the vehicle must stop (e.g. no valid trajectory, stale GNSS).
* ``FATAL`` – the module cannot continue (e.g. invalid configuration, model file missing);
  the runtime requests an emergency stop / shutdown.

Expected, frequent outcomes (such as "no collision-free candidate") are reported through
status enums in messages, not exceptions. Exceptions are for failures.
"""

from __future__ import annotations

from enum import Enum


class Severity(Enum):
    RECOVERABLE = "recoverable"
    TEMPORARY = "temporary"
    FATAL = "fatal"


class RtkadError(Exception):
    """Base class of all stack errors."""

    severity: Severity = Severity.TEMPORARY

    def __init__(self, message: str, *, module: str | None = None) -> None:
        super().__init__(message)
        self.module = module

    def __str__(self) -> str:
        base = super().__str__()
        return f"[{self.module}] {base}" if self.module else base


class ConfigError(RtkadError):
    """Invalid or inconsistent configuration (detected at startup)."""

    severity = Severity.FATAL


class ModelLoadError(RtkadError):
    """A neural network or its weights could not be loaded."""

    severity = Severity.FATAL


class ModelInferenceFailure(RtkadError):
    """Inference raised or produced an unusable output for one frame."""

    severity = Severity.TEMPORARY


class LocalizationUnavailable(RtkadError):
    """No valid / fresh localization estimate is available."""

    severity = Severity.TEMPORARY


class SensorTimeout(RtkadError):
    """A sensor stopped delivering data within its timeout."""

    severity = Severity.TEMPORARY


class DriverError(RtkadError):
    """Hardware I/O error (serial port, camera)."""

    severity = Severity.TEMPORARY


class ProtocolError(RtkadError):
    """Malformed data on a hardware protocol (e.g. NMEA checksum, actuator frame)."""

    severity = Severity.RECOVERABLE


class MapError(RtkadError):
    """The map file is missing or inconsistent."""

    severity = Severity.FATAL


class MapQueryFailure(RtkadError):
    """A map query could not be answered (e.g. no lane near the position)."""

    severity = Severity.RECOVERABLE


class RoutingFailure(RtkadError):
    """No route exists between the requested start and destination."""

    severity = Severity.RECOVERABLE


class PlannerFailure(RtkadError):
    """The motion planner could not run (as opposed to 'no feasible candidate')."""

    severity = Severity.TEMPORARY


class InvalidTrajectory(RtkadError):
    """A trajectory violated validity checks (non-finite values, discontinuities, limits)."""

    severity = Severity.TEMPORARY


class ActuatorFault(RtkadError):
    """Commands cannot be delivered to the vehicle actuators."""

    severity = Severity.FATAL


class StateTransitionError(RtkadError):
    """An illegal system state transition was requested."""

    severity = Severity.RECOVERABLE
