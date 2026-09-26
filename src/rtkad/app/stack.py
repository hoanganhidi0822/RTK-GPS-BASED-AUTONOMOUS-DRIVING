"""Composition root: builds the complete stack for a profile (sim / vehicle / replay).

This is the only place that knows concrete classes; every module receives its inputs and
outputs (topics/queues) and its configuration explicitly (dependency injection), which is
what makes the modules testable in isolation and the whole stack runnable in simulation.

Autonomy group (fixed rate, sequential, in this order)::

    [sim: vehicle model -> GNSS -> perception | replay: GNSS log]
    localization -> system (safety + state machine) -> planning -> control
    [replay: dry-run actuator] -> POI monitor -> metrics reporter

Vehicle services (own threads): GNSS reader, STM32 writer, camera, perception, keyboard,
audio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rtkad.common.clock import Clock, MonotonicClock, SimClock
from rtkad.common.errors import ConfigError, MapError
from rtkad.common.frames import GeoReference
from rtkad.common.log import get_logger
from rtkad.common.metrics import CpuMeter, MetricsRegistry
from rtkad.config.schema import ProfileMode, RouteSource, StackConfig
from rtkad.control.controller import ControlModule, VehicleController
from rtkad.localization.gnss_localizer import GnssLocalizer
from rtkad.localization.module import LocalizationModule
from rtkad.mapping.io import load_map
from rtkad.mapping.model import HDMap
from rtkad.mapping.query import MapQuery
from rtkad.mapping.validation import IssueLevel, has_errors, validate_map
from rtkad.msgs.system import Command, CommandType, Event, SystemState
from rtkad.planning.module import PlanningModule
from rtkad.planning.motion_planner import MotionPlanner
from rtkad.routing.router import LaneGraphRouter, RouterConfig
from rtkad.runtime import topics
from rtkad.runtime.bus import BoundedQueue, Broadcast, MessageBus
from rtkad.runtime.executor import SequentialExecutor, ThreadedExecutor
from rtkad.runtime.module import HealthRegistry, Module
from rtkad.system.manager import ManagerConfig, RouteProvider, SystemManager
from rtkad.system.module import SystemModule
from rtkad.system.route_providers import LaneGraphRouteProvider, WaypointFileRouteProvider
from rtkad.system.safety import SafetyMonitor

log = get_logger(__name__)


class MetricsReporter(Module):
    """Logs a one-line metrics summary (latencies, rates, queues, CPU) periodically."""

    name = "metrics_reporter"
    critical = False

    def __init__(self, metrics: MetricsRegistry, bus: MessageBus, period_s: float) -> None:
        self.metrics = metrics
        self.bus = bus
        self.period_s = period_s
        self._next: float | None = None
        self._cpu = CpuMeter()

    def step(self, now: float) -> None:
        if self._next is None:
            self._next = now + self.period_s
            return
        if now < self._next:
            return
        self._next = now + self.period_s
        cpu = self._cpu.sample()
        self.metrics.set_gauge("process.cpu_percent", cpu)
        queues = {k: v for k, v in self.bus.queue_stats().items() if v[1] or v[0]}
        log.info("metrics: %s cpu=%.0f%% queues=%s", self.metrics.format_summary(), cpu, queues)


class AutoDestination(Module):
    """Requests the configured default destination once the system becomes IDLE."""

    name = "auto_destination"
    critical = False

    def __init__(self, bus: MessageBus, destination: str) -> None:
        self.status = bus.topic(topics.SYSTEM_STATUS)
        self.commands = bus.queue(topics.COMMANDS)
        self.destination = destination
        self.sent = False

    def step(self, now: float) -> None:
        st = self.status.latest()
        if not self.sent and st is not None and st.state is SystemState.IDLE:
            self.commands.put(
                Command(CommandType.SET_DESTINATION, now, "startup", destination=self.destination)
            )
            self.sent = True


@dataclass
class Stack:
    cfg: StackConfig
    bus: MessageBus
    clock: Clock
    executor: SequentialExecutor | ThreadedExecutor
    metrics: MetricsRegistry
    health: HealthRegistry
    hd_map: HDMap | None
    manager: SystemManager
    event_log: BoundedQueue[Event]
    sim: object | None = None  # rtkad.app.sim_wiring.SimHandles in simulation
    extras: dict[str, object] = field(default_factory=dict)

    def command(self, type_: CommandType, **kwargs: str) -> None:
        self.bus.queue(topics.COMMANDS).put(Command(type_, self.clock.now(), "api", **kwargs))

    @property
    def state(self) -> SystemState:
        st = self.bus.topic(topics.SYSTEM_STATUS).latest()
        return SystemState.INITIALIZING if st is None else st.state

    def shutdown(self) -> None:
        self.executor.shutdown()


def load_hd_map(cfg: StackConfig) -> HDMap:
    hd_map = load_map(cfg.resolve(cfg.map.map_file))
    issues = validate_map(hd_map)
    for issue in issues:
        if issue.level is not IssueLevel.INFO:
            log.warning("map: %s", issue)
    if has_errors(issues):
        raise MapError("map validation failed (see warnings above)")
    origin = cfg.localization.origin
    if not (
        math.isclose(hd_map.geo.lat0_deg, origin.lat_deg, abs_tol=1e-9)
        and math.isclose(hd_map.geo.lon0_deg, origin.lon_deg, abs_tol=1e-9)
    ):
        raise ConfigError(
            "localization.origin must equal the map origin "
            f"({hd_map.geo.lat0_deg}, {hd_map.geo.lon0_deg})"
        )
    return hd_map


def build_stack(cfg: StackConfig, *, realtime: bool = False) -> Stack:
    mode = cfg.profile.mode
    metrics = MetricsRegistry()
    health = HealthRegistry()
    bus = MessageBus(cfg.runtime.command_queue_size)
    deterministic = mode is not ProfileMode.VEHICLE and not realtime
    clock: Clock = SimClock() if deterministic else MonotonicClock()
    executor: SequentialExecutor | ThreadedExecutor
    if isinstance(clock, SimClock):
        executor = SequentialExecutor(
            clock,
            metrics=metrics,
            health=health,
            max_consecutive_errors=cfg.runtime.max_consecutive_errors,
        )
    else:
        executor = ThreadedExecutor(
            clock,
            metrics=metrics,
            health=health,
            max_consecutive_errors=cfg.runtime.max_consecutive_errors,
            shutdown_timeout_s=cfg.runtime.shutdown_timeout_s,
        )

    # ---------------------------------------------------------------- map + routing
    hd_map: HDMap | None = None
    routes: RouteProvider
    geo = GeoReference(cfg.localization.origin.lat_deg, cfg.localization.origin.lon_deg)
    if cfg.route.source is RouteSource.LANE_GRAPH:
        hd_map = load_hd_map(cfg)
        rc = cfg.routing
        routes = LaneGraphRouteProvider(
            LaneGraphRouter(
                MapQuery(hd_map),
                RouterConfig(
                    rc.start_search_radius_m,
                    math.radians(rc.start_max_heading_error_deg),
                    rc.goal_snap_radius_m,
                ),
            )
        )
    else:
        if cfg.route.waypoint_file is None:
            raise ConfigError("route.source=waypoint_file requires route.waypoint_file")
        routes = WaypointFileRouteProvider(cfg.resolve(cfg.route.waypoint_file), geo)

    # ---------------------------------------------------------------- channels
    gnss_q = bus.queue(topics.GNSS_FIX, 64)
    commands = bus.queue(topics.COMMANDS, cfg.runtime.command_queue_size)
    events: Broadcast[Event] = bus.broadcast(topics.EVENTS, cfg.runtime.event_queue_size)
    event_log = events.subscribe("log")
    route_topic = bus.topic(topics.ROUTE)

    def publish_event(ev: Event) -> None:
        log.info("event %s %s", ev.name, ev.detail)
        events.publish(ev)

    # ---------------------------------------------------------------- core modules
    localizer = GnssLocalizer(
        cfg.localization, cfg.vehicle.gnss_antenna, cfg.gnss.max_correction_age_s
    )
    localization = LocalizationModule(localizer, gnss_q, bus.topic(topics.VEHICLE_STATE), metrics)
    manager = SystemManager(
        ManagerConfig(
            auto_engage=cfg.route.auto_engage,
            max_replanning_s=cfg.system.safety.max_replanning_s,
            initialization_timeout_s=cfg.system.initialization_timeout_s,
        ),
        routes,
        route_topic.publish,
        publish_event,
        request_shutdown=(
            executor.request_stop if isinstance(executor, ThreadedExecutor) else (lambda: None)
        ),
        start_time=clock.now(),
    )
    system = SystemModule(
        manager,
        SafetyMonitor(cfg.system.safety),
        health,
        commands=commands,
        vehicle=bus.topic(topics.VEHICLE_STATE),
        perception=bus.topic(topics.PERCEPTION),
        actuator=bus.topic(topics.ACTUATOR_STATUS),
        planner=bus.topic(topics.PLANNER_OUTPUT),
        safety_out=bus.topic(topics.SAFETY_STATUS),
        status_out=bus.topic(topics.SYSTEM_STATUS),
    )
    planning = PlanningModule(
        MotionPlanner(cfg.planning),
        vehicle=bus.topic(topics.VEHICLE_STATE),
        route=route_topic,
        perception=bus.topic(topics.PERCEPTION),
        system=bus.topic(topics.SYSTEM_STATUS),
        out=bus.topic(topics.PLANNER_OUTPUT),
        localization_timeout_s=cfg.control.localization_timeout_s,
        metrics=metrics,
    )
    control = ControlModule(
        VehicleController(cfg.control, cfg.vehicle, 1.0 / cfg.runtime.autonomy_rate_hz),
        cfg.actuator,
        vehicle=bus.topic(topics.VEHICLE_STATE),
        planner=bus.topic(topics.PLANNER_OUTPUT),
        perception=bus.topic(topics.PERCEPTION),
        command_out=bus.topic(topics.CONTROL_COMMAND),
        actuator_out=bus.topic(topics.ACTUATOR_COMMAND),
        metrics=metrics,
    )

    group = executor.add_group("autonomy", cfg.runtime.autonomy_rate_hz)
    stack = Stack(cfg, bus, clock, executor, metrics, health, hd_map, manager, event_log)

    # ---------------------------------------------------------------- profile specific
    if mode is ProfileMode.SIM:
        from rtkad.app.sim_wiring import add_simulation

        stack.sim = add_simulation(stack, group, gnss_q, geo)
    elif mode is ProfileMode.REPLAY:
        from rtkad.drivers.gnss.replay import GnssReplayModule, load_gnss_csv
        from rtkad.drivers.stm32 import DryRunActuator

        if cfg.profile.replay_file is None:
            raise ConfigError("profile.replay_file is required in replay mode")
        replay = GnssReplayModule(
            load_gnss_csv(cfg.resolve(cfg.profile.replay_file)), gnss_q, cfg.profile.replay_speed
        )
        group.add(replay)
        stack.extras["replay"] = replay
    group.add(localization).add(system).add(planning, cfg.runtime.planning_divider).add(control)
    if mode is ProfileMode.REPLAY:
        from rtkad.drivers.stm32 import DryRunActuator

        dry = DryRunActuator(bus.topic(topics.ACTUATOR_COMMAND), bus.topic(topics.ACTUATOR_STATUS))
        group.add(dry)
        stack.extras["actuator"] = dry
    if mode is ProfileMode.VEHICLE:
        from rtkad.app.vehicle_wiring import add_vehicle_services

        assert isinstance(executor, ThreadedExecutor)
        add_vehicle_services(stack, executor, gnss_q)
    if hd_map is not None and cfg.hmi.poi_announcements:
        from rtkad.hmi.poi import PoiMonitor

        group.add(
            PoiMonitor(
                hd_map.pois,
                bus.topic(topics.VEHICLE_STATE),
                bus.topic(topics.SYSTEM_STATUS),
                publish_event,
            )
        )
    if cfg.route.default_destination:
        group.add(AutoDestination(bus, cfg.route.default_destination))
    group.add(MetricsReporter(metrics, bus, cfg.runtime.metrics_log_period_s))
    if isinstance(executor, ThreadedExecutor):
        from rtkad.app.vehicle_wiring import add_operator_services

        add_operator_services(stack, executor, events)
    return stack
