"""Vehicle controller: planner output + vehicle state -> ControlCommand (+ actuator command).

Per cycle:

* **watchdogs** – a stale or missing trajectory / localization while driving turns the
  longitudinal mode into STOP (the prototype blocked inside the GNSS read instead and kept
  sending nothing, i.e. the board kept the last command);
* **lateral** – pure pursuit on the latest valid trajectory, or the road-following PID when
  the behaviour layer selected the camera fallback; otherwise the last steering is held;
* **steering filter** – first-order low-pass with the time constant of the current regime
  (normal / fallback / fallback at an intersection), optional slew-rate limit;
* **longitudinal** – :class:`~rtkad.control.longitudinal.SpeedLevelController`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rtkad.common.frames import FrameId
from rtkad.common.geometry import angle_diff, polyline_arc_length, project_to_polyline
from rtkad.common.metrics import MetricsRegistry
from rtkad.config.schema import ActuatorConfig, ControlConfig, VehicleConfig
from rtkad.control.actuation import to_actuator_command
from rtkad.control.filters import LowPassFilter, RateLimiter
from rtkad.control.longitudinal import SpeedLevelController
from rtkad.control.pure_pursuit import PurePursuit
from rtkad.control.road_following import RoadFollowingPid
from rtkad.msgs.base import Header
from rtkad.msgs.control import (
    ActuatorCommand,
    ControlCommand,
    ControllerDebug,
    ControllerStatus,
)
from rtkad.msgs.localization import LocalizationStatus, VehicleState
from rtkad.msgs.perception import PerceptionResult
from rtkad.msgs.planning import (
    BehaviorDecision,
    LateralSource,
    LongitudinalMode,
    PlannerOutput,
    PlannerStatus,
)
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Module

_STOPPED_MODES = (
    LongitudinalMode.DISENGAGED,
    LongitudinalMode.HOLD,
    LongitudinalMode.EMERGENCY_STOP,
)


@dataclass(frozen=True, slots=True)
class ControllerInput:
    now: float
    vehicle: VehicleState | None
    planner: PlannerOutput | None
    perception: PerceptionResult | None


DISENGAGED_DECISION = BehaviorDecision(
    LongitudinalMode.DISENGAGED, LateralSource.HOLD, 0.0, ("no planner output",)
)


class VehicleController:
    def __init__(self, cfg: ControlConfig, vehicle: VehicleConfig, nominal_dt: float) -> None:
        self.cfg = cfg
        self.nominal_dt = nominal_dt
        self.pure_pursuit = PurePursuit(
            cfg.pure_pursuit.lookahead_m,
            vehicle.wheelbase_m,
            math.radians(vehicle.max_steer_deg),
            cfg.pure_pursuit.use_actual_lookahead_distance,
        )
        sf = cfg.steering_filter
        self.steer_filter = LowPassFilter(sf.tau_s)
        self.rate_limiter = (
            RateLimiter(math.radians(sf.max_rate_deg_s)) if sf.max_rate_deg_s else None
        )
        self.speed = SpeedLevelController(cfg.longitudinal)
        self.road_pid = RoadFollowingPid(cfg.road_following)
        self.max_steer_rad = math.radians(vehicle.max_steer_deg)
        self._last_t: float | None = None
        self._raw_steer = 0.0
        self._road_seq = -1
        self._seq = 0

    def compute(self, inp: ControllerInput) -> ControlCommand:
        now = inp.now
        dt = self.nominal_dt if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now
        planner = inp.planner
        decision = planner.decision if planner is not None else DISENGAGED_DECISION
        mode = decision.longitudinal
        status = ControllerStatus.OK
        dbg: dict[str, float] = {}

        vs = inp.vehicle
        loc_ok = (
            vs is not None
            and vs.status is not LocalizationStatus.LOST
            and now - vs.header.stamp <= self.cfg.localization_timeout_s
        )
        traj = None
        if planner is not None and planner.trajectory is not None:
            age = now - planner.header.stamp
            dbg["trajectory_age_s"] = age
            if planner.status is PlannerStatus.OK and age <= self.cfg.trajectory_timeout_s:
                traj = planner.trajectory

        # ------------------------------------------------------------- lateral
        road = inp.perception.road_following if inp.perception is not None else None
        if decision.lateral is LateralSource.ROAD_FOLLOWING and road is not None:
            status = ControllerStatus.FALLBACK_ROAD_FOLLOWING
            assert inp.perception is not None
            seq = inp.perception.frame_seq
            if seq != self._road_seq:
                self._road_seq = seq
                deg_right = self.road_pid.update(road.error_px, inp.perception.header.stamp)
                self._raw_steer = RoadFollowingPid.to_vehicle_frame(deg_right)
            dbg["road_following_error_px"] = road.error_px
        else:
            if decision.lateral is not LateralSource.ROAD_FOLLOWING:
                self.road_pid.reset()
            if traj is not None and loc_ok and vs is not None:
                xy = traj.xy()
                pp = self.pure_pursuit.compute(vs.pose.x, vs.pose.y, vs.pose.yaw, xy)
                self._raw_steer = pp.steering_rad
                proj = project_to_polyline(xy, polyline_arc_length(xy), (vs.pose.x, vs.pose.y))
                dbg.update(
                    lookahead_x=pp.lookahead_x,
                    lookahead_y=pp.lookahead_y,
                    lookahead_distance_m=pp.lookahead_distance_m,
                    alpha_rad=pp.alpha_rad,
                    cross_track_error_m=proj.lateral,
                    heading_error_rad=angle_diff(vs.pose.yaw, proj.heading),
                )

        # ------------------------------------------------------------- watchdogs
        driving = mode not in _STOPPED_MODES
        if driving and not loc_ok and decision.lateral is not LateralSource.ROAD_FOLLOWING:
            status, mode = ControllerStatus.LOCALIZATION_STALE, LongitudinalMode.STOP
        elif driving and traj is None and decision.lateral is not LateralSource.ROAD_FOLLOWING:
            status = (
                ControllerStatus.TRAJECTORY_STALE
                if planner is not None and planner.trajectory is not None
                else ControllerStatus.NO_TRAJECTORY
            )
            mode = LongitudinalMode.STOP
        elif mode is LongitudinalMode.DISENGAGED:
            status = ControllerStatus.DISENGAGED
        elif (
            mode
            in (
                LongitudinalMode.HOLD,
                LongitudinalMode.EMERGENCY_STOP,
                LongitudinalMode.STOP,
                LongitudinalMode.YIELD_STOP,
            )
            and status is ControllerStatus.OK
        ):
            status = ControllerStatus.STOPPING

        # ------------------------------------------------------------- steering shaping
        sf = self.cfg.steering_filter
        tau = sf.tau_s
        if decision.road_following_fallback:
            tau = (
                sf.tau_road_following_intersection_s
                if decision.at_intersection
                else sf.tau_road_following_s
            )
        raw = min(max(self._raw_steer, -self.max_steer_rad), self.max_steer_rad)
        steer = self.steer_filter.update(raw, dt, tau)
        if self.rate_limiter is not None:
            steer = self.rate_limiter.update(steer, dt)
        dbg["raw_steer_rad"] = raw

        # ------------------------------------------------------------- longitudinal
        speed = vs.speed if vs is not None else 0.0
        lon = self.speed.update(
            mode,
            speed,
            dt,
            fallback=decision.road_following_fallback,
            distance_to_goal_m=decision.distance_to_goal_m,
            resumed=decision.resumed,
        )
        self._seq += 1
        return ControlCommand(
            header=Header(now, FrameId.BASE_LINK, self._seq),
            steering_angle_rad=steer,
            target_speed_mps=decision.target_speed_mps,
            speed_level=lon.level,
            brake=lon.brake,
            status=status,
            longitudinal_mode=mode,
            lateral_source=decision.lateral,
            debug=ControllerDebug(**dbg),
        )


class ControlModule(Module):
    name = "control"

    def __init__(
        self,
        controller: VehicleController,
        actuator_cfg: ActuatorConfig,
        *,
        vehicle: Topic[VehicleState],
        planner: Topic[PlannerOutput],
        perception: Topic[PerceptionResult],
        command_out: Topic[ControlCommand],
        actuator_out: Topic[ActuatorCommand],
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.controller = controller
        self.actuator_cfg = actuator_cfg
        self.vehicle = vehicle
        self.planner = planner
        self.perception = perception
        self.command_out = command_out
        self.actuator_out = actuator_out
        self.metrics = metrics or MetricsRegistry()

    def step(self, now: float) -> None:
        cmd = self.controller.compute(
            ControllerInput(
                now, self.vehicle.latest(), self.planner.latest(), self.perception.latest()
            )
        )
        self.command_out.publish(cmd)
        self.actuator_out.publish(to_actuator_command(cmd, self.actuator_cfg))
        cte = cmd.debug.cross_track_error_m
        if not np.isnan(cte):
            self.metrics.observe("control.abs_cross_track_m", abs(cte))
