"""Structured debug data: everything the viewer / recorder shows, in one immutable object.

The visualization never reaches into modules; it only reads the bus topics and turns them
into a :class:`DebugSnapshot` (MAP frame, SI units + explicit display units).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from rtkad.common.frames import base_link_to_map
from rtkad.msgs.geometry import Pose2D
from rtkad.runtime import topics
from rtkad.runtime.bus import MessageBus


@dataclass(frozen=True, slots=True)
class ObjectView:
    object_class: str
    x: float  # MAP [m]
    y: float  # MAP [m]
    x_base: float  # BASE_LINK forward [m]
    y_base: float  # BASE_LINK left [m]


@dataclass(frozen=True, slots=True)
class DebugSnapshot:
    t: float
    # ego
    ego: Pose2D | None = None
    speed_mps: float = 0.0
    localization: str = "-"
    fix_quality: str = "-"
    # system
    state: str = "-"
    state_reason: str = ""
    operator_message: str = ""
    destination: str | None = None
    faults: tuple[str, ...] = ()
    use_road_following: bool = False
    # route / planning
    route_xy: list[tuple[float, float]] = field(default_factory=list)
    trajectory_xy: list[tuple[float, float]] = field(default_factory=list)
    candidates_xy: list[list[tuple[float, float]]] = field(default_factory=list)
    obstacles_xy: list[tuple[float, float]] = field(default_factory=list)
    planner_status: str = "-"
    planner_time_ms: float = math.nan
    planner_feasible: int = 0
    planner_candidates: int = 0
    planner_rejected: dict[str, int] = field(default_factory=dict)
    frenet_s: float = math.nan
    frenet_d: float = math.nan
    longitudinal_mode: str = "-"
    lateral_source: str = "-"
    target_speed_mps: float = 0.0
    distance_to_goal_m: float = math.inf
    decision_reasons: tuple[str, ...] = ()
    # control
    controller_status: str = "-"
    steer_deg: float = 0.0  # vehicle frame, positive = left [deg]
    raw_steer_deg: float = math.nan
    speed_level: int = 0
    brake: bool = False
    lookahead_xy: tuple[float, float] | None = None
    cross_track_m: float = math.nan
    heading_error_deg: float = math.nan
    actuator_frame: str = "-"
    # perception
    objects: list[ObjectView] = field(default_factory=list)
    road_error_px: float = math.nan
    perception_age_s: float = math.nan
    # runtime
    metrics: str = ""

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = _jsonable(asdict(self))
        return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 4)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _xy(arr: Any, step: int = 1) -> list[tuple[float, float]]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return []
    return [(float(p[0]), float(p[1])) for p in a[::step]]


def collect_snapshot(bus: MessageBus, now: float, metrics: str = "") -> DebugSnapshot:
    """Read the latest message of every topic and assemble a snapshot."""
    vs = bus.topic(topics.VEHICLE_STATE).latest()
    system = bus.topic(topics.SYSTEM_STATUS).latest()
    safety = bus.topic(topics.SAFETY_STATUS).latest()
    route = bus.topic(topics.ROUTE).latest()
    plan = bus.topic(topics.PLANNER_OUTPUT).latest()
    cmd = bus.topic(topics.CONTROL_COMMAND).latest()
    act = bus.topic(topics.ACTUATOR_COMMAND).latest()
    perc = bus.topic(topics.PERCEPTION).latest()

    kw: dict[str, Any] = {"t": now, "metrics": metrics}
    if vs is not None:
        kw.update(
            ego=vs.pose,
            speed_mps=vs.speed,
            localization=vs.status.value,
            fix_quality=vs.fix_quality.name,
        )
    if system is not None:
        kw.update(
            state=system.state.value,
            state_reason=system.reason,
            operator_message=system.operator_message,
            destination=system.destination,
        )
    if safety is not None:
        kw.update(faults=safety.faults, use_road_following=safety.use_road_following)
    if route is not None:
        step = max(1, len(route.points) // 400)
        kw["route_xy"] = _xy(route.points, step)
    if plan is not None:
        dbg = plan.debug
        kw.update(
            planner_status=plan.status.value,
            planner_time_ms=dbg.planning_time_s * 1e3,
            planner_feasible=dbg.num_feasible,
            planner_candidates=dbg.num_candidates,
            planner_rejected=dict(dbg.rejected),
            candidates_xy=[_xy(c) for c in dbg.candidates_xy],
            obstacles_xy=_xy(dbg.obstacles_xy),
            longitudinal_mode=plan.decision.longitudinal.value,
            lateral_source=plan.decision.lateral.value,
            target_speed_mps=plan.decision.target_speed_mps,
            distance_to_goal_m=plan.decision.distance_to_goal_m,
            decision_reasons=plan.decision.reasons,
        )
        if dbg.frenet_state is not None:
            kw.update(frenet_s=dbg.frenet_state.s, frenet_d=dbg.frenet_state.d)
        if plan.trajectory is not None:
            kw["trajectory_xy"] = _xy(plan.trajectory.xy())
    if cmd is not None:
        d = cmd.debug
        kw.update(
            controller_status=cmd.status.value,
            steer_deg=math.degrees(cmd.steering_angle_rad),
            raw_steer_deg=math.degrees(d.raw_steer_rad),
            speed_level=cmd.speed_level,
            brake=cmd.brake,
            cross_track_m=d.cross_track_error_m,
            heading_error_deg=math.degrees(d.heading_error_rad),
            road_error_px=d.road_following_error_px,
        )
        if not math.isnan(d.lookahead_x):
            kw["lookahead_xy"] = (d.lookahead_x, d.lookahead_y)
    if act is not None:
        from rtkad.drivers.stm32 import command_frame

        kw["actuator_frame"] = command_frame(act)
    if perc is not None:
        kw["perception_age_s"] = now - perc.header.stamp
        if vs is not None and perc.objects:
            pts = base_link_to_map([(o.x, o.y) for o in perc.objects], vs.pose.to_se2())
            kw["objects"] = [
                ObjectView(o.object_class.value, float(p[0]), float(p[1]), o.x, o.y)
                for o, p in zip(perc.objects, pts, strict=True)
            ]
    return DebugSnapshot(**kw)
