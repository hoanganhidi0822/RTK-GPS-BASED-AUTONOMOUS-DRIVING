"""System manager: the single owner of the system state.

HMI adapters only produce :class:`~rtkad.msgs.system.Command` s; the manager validates
them against the current state, performs the transition, logs it with its reason and
broadcasts an :class:`~rtkad.msgs.system.Event`. Every transition goes through
:meth:`SystemManager._transition`, which checks it against :data:`ALLOWED`.

.. code-block:: text

    INITIALIZING --localized--> IDLE --SET_DESTINATION--> ROUTING --ok--> READY
    READY --START (or auto-engage)--> TRACKING <--rtk ok/lost--> DEGRADED
    TRACKING/DEGRADED --sensor fault--> SAFETY_STOP --cleared--> TRACKING/DEGRADED
    TRACKING/DEGRADED --no feasible trajectory--> REPLANNING --ok--> TRACKING/DEGRADED
    engaged --PAUSE--> PAUSED --RESUME--> TRACKING/DEGRADED
    engaged --goal reached--> COMPLETED --SET_DESTINATION--> ROUTING
    any --EMERGENCY_STOP / replanning timeout--> EMERGENCY_STOP --RESET--> READY/IDLE
    any --critical module failed--> FAILED
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from rtkad.common.errors import RoutingFailure, StateTransitionError
from rtkad.common.frames import FrameId
from rtkad.common.log import get_logger, set_system_state
from rtkad.msgs.base import Header
from rtkad.msgs.localization import VehicleState
from rtkad.msgs.planning import LongitudinalMode, PlannerOutput, PlannerStatus
from rtkad.msgs.routing import Route
from rtkad.msgs.system import (
    Command,
    CommandType,
    Event,
    SafetyStatus,
    SystemState,
    SystemStatus,
)

log = get_logger(__name__)
S = SystemState

ALLOWED: dict[SystemState, frozenset[SystemState]] = {
    S.INITIALIZING: frozenset({S.IDLE, S.FAILED, S.EMERGENCY_STOP}),
    S.IDLE: frozenset({S.ROUTING, S.FAILED, S.EMERGENCY_STOP}),
    S.ROUTING: frozenset({S.READY, S.IDLE, S.TRACKING, S.DEGRADED, S.FAILED, S.EMERGENCY_STOP}),
    S.READY: frozenset(
        {S.TRACKING, S.DEGRADED, S.ROUTING, S.IDLE, S.FAILED, S.EMERGENCY_STOP, S.SAFETY_STOP}
    ),
    S.TRACKING: frozenset(
        {
            S.DEGRADED,
            S.SAFETY_STOP,
            S.REPLANNING,
            S.PAUSED,
            S.COMPLETED,
            S.READY,
            S.ROUTING,
            S.FAILED,
            S.EMERGENCY_STOP,
        }
    ),
    S.DEGRADED: frozenset(
        {
            S.TRACKING,
            S.SAFETY_STOP,
            S.REPLANNING,
            S.PAUSED,
            S.COMPLETED,
            S.READY,
            S.ROUTING,
            S.FAILED,
            S.EMERGENCY_STOP,
        }
    ),
    S.SAFETY_STOP: frozenset(
        {
            S.TRACKING,
            S.DEGRADED,
            S.PAUSED,
            S.READY,
            S.ROUTING,
            S.FAILED,
            S.EMERGENCY_STOP,
            S.COMPLETED,
        }
    ),
    S.REPLANNING: frozenset(
        {
            S.TRACKING,
            S.DEGRADED,
            S.SAFETY_STOP,
            S.PAUSED,
            S.READY,
            S.ROUTING,
            S.FAILED,
            S.EMERGENCY_STOP,
            S.COMPLETED,
        }
    ),
    S.PAUSED: frozenset(
        {S.TRACKING, S.DEGRADED, S.READY, S.ROUTING, S.FAILED, S.EMERGENCY_STOP, S.SAFETY_STOP}
    ),
    S.COMPLETED: frozenset({S.ROUTING, S.IDLE, S.FAILED, S.EMERGENCY_STOP}),
    S.EMERGENCY_STOP: frozenset({S.READY, S.IDLE, S.FAILED}),
    S.FAILED: frozenset(),
}


class RouteProvider(Protocol):
    def plan(self, vehicle: VehicleState, destination: str, now: float) -> Route: ...


@dataclass(frozen=True, slots=True)
class ManagerConfig:
    auto_engage: bool = True
    max_replanning_s: float | None = None
    initialization_timeout_s: float | None = None


class SystemManager:
    def __init__(
        self,
        cfg: ManagerConfig,
        routes: RouteProvider | None,
        publish_route: Callable[[Route], object],
        publish_event: Callable[[Event], object],
        request_shutdown: Callable[[], None] = lambda: None,
        start_time: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.routes = routes
        self.publish_route = publish_route
        self.publish_event = publish_event
        self.request_shutdown = request_shutdown
        self.auto_engage = cfg.auto_engage
        self.state = S.INITIALIZING
        self.previous = S.INITIALIZING
        self.since = start_time
        self.reason = "startup"
        self.destination: str | None = None
        self.route: Route | None = None
        self.message = "Initializing"
        self._start_time = start_time
        self._last_pedestrian = False
        self._seq = 0
        set_system_state(self.state.value)

    # ------------------------------------------------------------------ transitions
    def _transition(self, target: SystemState, reason: str, now: float) -> None:
        if target is self.state:
            return
        if target not in ALLOWED[self.state]:
            raise StateTransitionError(f"{self.state.value} -> {target.value} not allowed")
        log.info("state %s -> %s (%s)", self.state.value, target.value, reason)
        self.previous, self.state, self.since, self.reason = self.state, target, now, reason
        set_system_state(target.value)
        self.publish_event(Event(now, "state_changed", f"{target.value}: {reason}"))

    def _try(self, target: SystemState, reason: str, now: float) -> bool:
        try:
            self._transition(target, reason, now)
        except StateTransitionError as exc:
            log.warning("rejected: %s (%s)", exc, reason)
            self.message = f"Rejected: {reason}"
            return False
        return True

    @staticmethod
    def _driving_state(safety: SafetyStatus | None) -> SystemState:
        return S.DEGRADED if safety is not None and safety.use_road_following else S.TRACKING

    # ------------------------------------------------------------------ commands
    def handle_command(
        self, cmd: Command, now: float, vehicle: VehicleState | None, safety: SafetyStatus | None
    ) -> None:
        log.info("command %s from %s", cmd.type.value, cmd.source)
        t = cmd.type
        if t is CommandType.EMERGENCY_STOP:
            if self.state is not S.FAILED:
                self._try(S.EMERGENCY_STOP, f"operator emergency stop ({cmd.source})", now)
        elif t is CommandType.RESET_EMERGENCY:
            if self.state is S.EMERGENCY_STOP:
                self._try(S.READY if self.route else S.IDLE, "emergency reset", now)
        elif t is CommandType.SET_DESTINATION:
            if cmd.destination:
                self._route_to(cmd.destination, now, vehicle, safety)
        elif t is CommandType.START_AUTONOMOUS:
            if self.state in (S.READY, S.PAUSED):
                self._engage(now, safety, "operator start")
            else:
                self.message = f"Cannot start in {self.state.value}"
        elif t is CommandType.STOP_AUTONOMOUS:
            if self.state.engaged:
                self._try(S.READY, "operator stop", now)
        elif t is CommandType.PAUSE:
            if self.state.engaged and self.state is not S.PAUSED:
                self._try(S.PAUSED, "operator pause", now)
        elif t is CommandType.RESUME:
            if self.state is S.PAUSED:
                self._engage(now, safety, "operator resume")
        elif t is CommandType.CHANGE_MODE:
            if cmd.mode in ("auto_engage", "manual_engage"):
                self.auto_engage = cmd.mode == "auto_engage"
                self.message = f"Mode: {cmd.mode}"
            else:
                self.message = f"Unknown mode {cmd.mode!r}"
        elif t is CommandType.SET_PARKING_TARGET:
            self.message = "Parking manoeuvres are not supported by the planner"
            log.warning("parking target %s rejected: not supported", cmd.parking_slot)
        elif t is CommandType.SHUTDOWN:
            self.request_shutdown()

    def _engage(self, now: float, safety: SafetyStatus | None, reason: str) -> None:
        if safety is not None and safety.must_stop:
            self.message = "Cannot engage: " + "; ".join(safety.faults)
            log.warning("engage refused: %s", safety.faults)
            return
        self._try(self._driving_state(safety), reason, now)

    def _route_to(
        self,
        destination: str,
        now: float,
        vehicle: VehicleState | None,
        safety: SafetyStatus | None,
    ) -> None:
        if self.state in (S.INITIALIZING, S.FAILED, S.EMERGENCY_STOP) or vehicle is None:
            self.message = f"Cannot route in {self.state.value}"
            return
        if self.routes is None:
            self.message = "No route provider configured"
            return
        if not self._try(S.ROUTING, f"destination {destination}", now):
            return
        try:
            route = self.routes.plan(vehicle, destination, now)
        except RoutingFailure as exc:
            log.error("routing to %s failed: %s", destination, exc)
            self.message = f"No route to {destination}"
            self.publish_event(Event(now, "routing_failed", str(exc)))
            self._try(S.IDLE, "routing failed", now)
            return
        for w in route.warnings:
            log.warning("route %s: %s", destination, w)
        self.route, self.destination = route, destination
        self.publish_route(route)
        self.publish_event(Event(now, "route_ready", destination))
        self.message = f"Route to {destination}: {route.length_m:.0f} m"
        self._try(S.READY, "route ready", now)
        if self.auto_engage:
            self._engage(now, safety, "auto-engage")

    # ------------------------------------------------------------------ cycle
    def update(
        self,
        now: float,
        commands: list[Command],
        vehicle: VehicleState | None,
        safety: SafetyStatus,
        planner: PlannerOutput | None,
        failed_modules: list[str],
    ) -> SystemStatus:
        if failed_modules and self.state is not S.FAILED:
            self._transition(S.FAILED, f"critical module(s) failed: {failed_modules}", now)
        for cmd in commands:
            self.handle_command(cmd, now, vehicle, safety)

        st = self.state
        if st is S.INITIALIZING:
            if vehicle is not None and now - vehicle.header.stamp <= 1.0:
                self._transition(S.IDLE, "localization available", now)
            elif (
                self.cfg.initialization_timeout_s is not None
                and now - self._start_time > self.cfg.initialization_timeout_s
            ):
                self._transition(S.FAILED, "initialization timeout (no localization)", now)
        elif st in (S.TRACKING, S.DEGRADED, S.SAFETY_STOP, S.REPLANNING):
            self._supervise(now, safety, planner)

        self._emit_scene_events(now, planner)
        self._seq += 1
        return SystemStatus(
            header=Header(now, FrameId.MAP, self._seq),
            state=self.state,
            previous_state=self.previous,
            reason=self.reason,
            destination=self.destination,
            state_since=self.since,
            operator_message=self.message,
        )

    def _supervise(self, now: float, safety: SafetyStatus, planner: PlannerOutput | None) -> None:
        driving = self._driving_state(safety)
        if planner is not None and planner.decision.goal_reached:
            self._transition(S.COMPLETED, f"destination {self.destination} reached", now)
            self.publish_event(Event(now, "destination_reached", self.destination or ""))
            self.message = f"Arrived: {self.destination}"
            return
        if safety.must_stop:
            if self.state is not S.SAFETY_STOP:
                self._transition(S.SAFETY_STOP, "; ".join(safety.faults) or "safety", now)
                self.message = "Safety stop: " + "; ".join(safety.faults)
            return
        if self.state is S.SAFETY_STOP:
            self._transition(driving, "safety conditions cleared", now)
            return
        replan = (
            planner is not None
            and planner.status is PlannerStatus.NO_FEASIBLE_CANDIDATE
            and driving is S.TRACKING
        )
        if self.state is S.REPLANNING:
            if planner is not None and planner.status is PlannerStatus.OK:
                self._transition(driving, "feasible trajectory found", now)
            elif (
                self.cfg.max_replanning_s is not None
                and now - self.since > self.cfg.max_replanning_s
            ):
                self._transition(S.EMERGENCY_STOP, "replanning timeout", now)
            return
        if replan:
            self._transition(S.REPLANNING, "no feasible trajectory (road blocked)", now)
            return
        if self.state is not driving:
            self._transition(
                driving,
                "RTK lost: camera road following" if driving is S.DEGRADED else "RTK recovered",
                now,
            )

    def _emit_scene_events(self, now: float, planner: PlannerOutput | None) -> None:
        stopping = (
            planner is not None and planner.decision.longitudinal is LongitudinalMode.YIELD_STOP
        )
        if stopping and not self._last_pedestrian:
            self.publish_event(Event(now, "collision_warning", "pedestrian in danger zone"))
            self.message = "Pedestrian ahead - stopping"
        self._last_pedestrian = stopping
