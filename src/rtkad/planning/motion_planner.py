"""Motion planner: one planning cycle as a pure-ish function of its inputs + context.

``MotionPlanner.plan(PlannerInput) -> PlannerOutput`` performs, in order:

1. reference-line management (rebuilt when a new route arrives);
2. Frenet state estimation: windowed projection around the previous ``s`` (global
   re-projection at start or when the vehicle is far from the reference); lateral rate and
   acceleration are taken from the previous plan one step ahead (prototype feedback scheme);
3. obstacle preparation: fresh perception objects of the planner classes are transformed
   into the MAP frame with the vehicle pose *at image capture time*;
4. behaviour decision (:mod:`rtkad.planning.behavior`);
5. Frenet sampling + collision checking (:mod:`rtkad.planning.frenet.planner`);
6. trajectory construction and validation.

Expected failures (no route, no localization, no feasible candidate) are reported through
``PlannerStatus``; the system manager decides what to do (e.g. REPLANNING).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from rtkad.common.frames import FrameId, base_link_to_map
from rtkad.common.geometry import polyline_arc_length
from rtkad.config.schema import InitialSpeedMode, PlanningConfig
from rtkad.localization.gnss_localizer import PoseHistory
from rtkad.msgs.base import Header
from rtkad.msgs.localization import LocalizationStatus, VehicleState
from rtkad.msgs.perception import DetectedObject, PerceptionResult
from rtkad.msgs.planning import (
    BehaviorDecision,
    FrenetState,
    PlannerDebugInfo,
    PlannerOutput,
    PlannerStatus,
    Trajectory,
)
from rtkad.msgs.routing import Route
from rtkad.msgs.system import SystemState, SystemStatus
from rtkad.planning.behavior import BehaviorInput, BehaviorPlanner
from rtkad.planning.frenet.planner import FrenetPath, FrenetPlanner, FrenetStart
from rtkad.planning.reference_line import ReferenceLine
from rtkad.planning.validation import validate_trajectory


@dataclass(frozen=True, slots=True)
class PlannerInput:
    now: float
    vehicle: VehicleState | None
    route: Route | None
    route_seq: int
    perception: PerceptionResult | None
    system: SystemStatus | None
    localization_timeout_s: float


@dataclass
class PlannerContext:
    """State carried between cycles (owned exclusively by the planner)."""

    reference: ReferenceLine | None = None
    route: Route | None = None
    route_seq: int = -1
    s_estimate: float | None = None
    previous_path: FrenetPath | None = None
    consecutive_failures: int = 0
    seq: int = 0
    pose_history: PoseHistory = field(default_factory=PoseHistory)


class MotionPlanner:
    def __init__(self, cfg: PlanningConfig) -> None:
        self.cfg = cfg
        self.frenet = FrenetPlanner(cfg.frenet, cfg.collision)
        self.behavior = BehaviorPlanner(cfg.behavior)
        self.ctx = PlannerContext()

    # ------------------------------------------------------------------ helpers
    def _update_route(self, route: Route | None, seq: int) -> None:
        if seq == self.ctx.route_seq:
            return
        self.ctx.route_seq = seq
        self.ctx.route = route
        self.ctx.reference = None if route is None else ReferenceLine(np.asarray(route.points))
        self.ctx.s_estimate = None
        self.ctx.previous_path = None
        self.ctx.consecutive_failures = 0

    def _fresh_objects(self, inp: PlannerInput) -> tuple[DetectedObject, ...]:
        p = inp.perception
        if p is None or inp.now - p.objects_stamp > self.cfg.behavior.perception_max_age_s:
            return ()
        return p.objects

    def _obstacles_map(
        self, objects: tuple[DetectedObject, ...], capture_stamp: float
    ) -> NDArray[np.float64]:
        classes = self.cfg.behavior.planner_obstacle_classes
        pts = [(o.x, o.y) for o in objects if o.object_class in classes]
        if not pts:
            return np.zeros((0, 2))
        pose = self.ctx.pose_history.pose_at(capture_stamp)
        if pose is None:
            return np.zeros((0, 2))
        return base_link_to_map(np.asarray(pts), pose.to_se2())

    def _output(
        self,
        inp: PlannerInput,
        status: PlannerStatus,
        decision: BehaviorDecision,
        trajectory: Trajectory | None = None,
        debug: PlannerDebugInfo | None = None,
    ) -> PlannerOutput:
        self.ctx.seq += 1
        stamp = inp.vehicle.header.stamp if inp.vehicle is not None else inp.now
        return PlannerOutput(
            Header(stamp, FrameId.MAP, self.ctx.seq),
            status,
            trajectory,
            decision,
            debug or PlannerDebugInfo(),
            self.ctx.consecutive_failures,
        )

    # ------------------------------------------------------------------ cycle
    def plan(self, inp: PlannerInput) -> PlannerOutput:
        t_start = time.perf_counter()
        self._update_route(inp.route, inp.route_seq)
        system_state = inp.system.state if inp.system is not None else SystemState.INITIALIZING
        state_since = inp.system.state_since if inp.system is not None else inp.now
        vs = inp.vehicle
        if vs is not None:
            self.ctx.pose_history.add(vs)
        objects = self._fresh_objects(inp)
        road = inp.perception.road_following if inp.perception is not None else None

        ref = self.ctx.reference
        goal_dist = math.inf
        if ref is not None and vs is not None and self.ctx.route is not None:
            gx, gy = self.ctx.route.goal_xy
            goal_dist = math.hypot(gx - vs.pose.x, gy - vs.pose.y)
        decision = self.behavior.decide(
            BehaviorInput(inp.now, system_state, state_since, objects, road, goal_dist)
        )

        localized = (
            vs is not None
            and vs.status is not LocalizationStatus.LOST
            and inp.now - vs.header.stamp <= inp.localization_timeout_s
        )
        if not localized or vs is None:
            return self._output(inp, PlannerStatus.LOCALIZATION_UNAVAILABLE, decision)
        if ref is None:
            return self._output(inp, PlannerStatus.NO_ROUTE, decision)

        # --- Frenet state estimation
        rl = self.cfg.reference_line
        proj = ref.project(
            vs.pose.x,
            vs.pose.y,
            s_hint=self.ctx.s_estimate,
            window=None if self.ctx.s_estimate is None else rl.projection_window_m,
        )
        if self.ctx.s_estimate is not None and abs(proj.d) > rl.reinitialize_distance_m:
            proj = ref.project(vs.pose.x, vs.pose.y)
        self.ctx.s_estimate = proj.s
        prev = self.ctx.previous_path
        d_d = float(prev.d_d[1]) if prev is not None and len(prev.d_d) > 1 else 0.0
        d_dd = float(prev.d_dd[1]) if prev is not None and len(prev.d_dd) > 1 else 0.0
        fcfg = self.cfg.frenet
        s_d = fcfg.initial_speed_mps
        if fcfg.initial_speed_mode is InitialSpeedMode.MEASURED:
            s_d = max(vs.speed, 0.0)
        start = FrenetStart(proj.s, s_d, proj.d, d_d, d_dd)

        capture = inp.perception.objects_stamp if inp.perception is not None else inp.now
        obstacles = self._obstacles_map(objects, capture)
        result = self.frenet.plan(ref, start, obstacles)
        debug = PlannerDebugInfo(
            planning_time_s=time.perf_counter() - t_start,
            num_candidates=result.num_candidates,
            num_feasible=result.num_feasible,
            rejected=result.rejected,
            best_cost=result.best_cost,
            best_offset_m=result.best.lateral_target if result.best else float("nan"),
            candidates_xy=result.candidates_xy,
            obstacles_xy=obstacles,
            frenet_state=FrenetState(proj.s, proj.d, d_d, d_dd),
            reference_s_range=(proj.s, ref.length),
        )
        best = result.best
        if best is None:
            self.ctx.consecutive_failures += 1
            self.ctx.previous_path = None
            return self._output(inp, PlannerStatus.NO_FEASIBLE_CANDIDATE, decision, None, debug)

        traj = self._trajectory(vs, best, decision.target_speed_mps)
        check = validate_trajectory(traj, (vs.pose.x, vs.pose.y), fcfg.max_speed_mps)
        if not check.ok:
            self.ctx.consecutive_failures += 1
            self.ctx.previous_path = None
            invalid = {f"invalid: {v}": 1 for v in check.violations}
            debug = replace(debug, rejected={**debug.rejected, **invalid})
            return self._output(inp, PlannerStatus.INVALID_OUTPUT, decision, None, debug)
        self.ctx.previous_path = best
        self.ctx.consecutive_failures = 0
        return self._output(inp, PlannerStatus.OK, decision, traj, debug)

    @staticmethod
    def _trajectory(vs: VehicleState, path: FrenetPath, target_speed: float) -> Trajectory:
        n = len(path.x)
        xy = np.column_stack((path.x, path.y))
        kappa = np.concatenate((path.c, path.c[-1:])) if len(path.c) else np.zeros(n)
        # The prototype drives the longitudinal axis with the behaviour layer's speed request;
        # s(t) of the Frenet candidate only sets the spacing of the path samples.
        return Trajectory.from_arrays(
            Header(vs.header.stamp, FrameId.MAP),
            x=path.x,
            y=path.y,
            yaw=path.yaw,
            s=polyline_arc_length(xy),
            v=np.full(n, target_speed),
            a=np.zeros(n),
            kappa=kappa[:n],
            t=path.t[:n],
        )
