"""Decision layer: turns the scene and the system state into a behaviour decision.

Priorities (highest first), mirroring the prototype's control loop:

1. system state: not engaged -> DISENGAGED; emergency/failed -> EMERGENCY_STOP;
   paused / replanning / goal reached / completed -> HOLD; sensor fault (SAFETY_STOP) -> STOP
2. pedestrian in the danger zone (debounced) -> YIELD_STOP until the zone has been clear
   for ``pedestrian_resume_s`` (the prototype did not restart the timer when the pedestrian
   came back during the countdown; this implementation does)
3. RTK lost (system DEGRADED) -> road-following fallback: fixed speed level; steering from
   the camera after the hand-over delay, trajectory steering while at an intersection
4. obstacle of a hazard class in the hazard zone -> HAZARD_SLOW
5. within ``goal_slowdown_radius_m`` of the goal -> GOAL_APPROACH
6. otherwise CRUISE
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rtkad.config.schema import BehaviorConfig
from rtkad.msgs.perception import DetectedObject, ObjectClass, RoadFollowingMeasurement
from rtkad.msgs.planning import BehaviorDecision, LateralSource, LongitudinalMode
from rtkad.msgs.system import SystemState


@dataclass(frozen=True, slots=True)
class BehaviorInput:
    now: float  # [s]
    system_state: SystemState
    state_since: float  # [s] time the system entered ``system_state``
    objects: tuple[DetectedObject, ...]  # fresh objects in BASE_LINK
    road_following: RoadFollowingMeasurement | None
    distance_to_goal_m: float
    lane_speed_limit_mps: float = math.inf


class PedestrianYield:
    """Debounced pedestrian stop with a resume delay."""

    def __init__(self, confirm_s: float, resume_s: float) -> None:
        self.confirm_s = confirm_s
        self.resume_s = resume_s
        self.stopped = False
        self._seen_since: float | None = None
        self._clear_since: float | None = None

    def update(self, present: bool, now: float) -> tuple[bool, bool]:
        """Returns ``(stop, resumed_this_cycle)``."""
        resumed = False
        if present:
            self._clear_since = None
            if self._seen_since is None:
                self._seen_since = now
            if not self.stopped and now - self._seen_since > self.confirm_s:
                self.stopped = True
        else:
            self._seen_since = None
            if self.stopped:
                if self._clear_since is None:
                    self._clear_since = now
                elif now - self._clear_since >= self.resume_s:
                    self.stopped = False
                    self._clear_since = None
                    resumed = True
        return self.stopped, resumed

    def reset(self) -> None:
        self.stopped = False
        self._seen_since = None
        self._clear_since = None


def goal_speed_factor(distance_m: float, offset_m: float = 5.0, gain_1pm: float = 1.0) -> float:
    """Logistic slow-down factor in [0, 1] (prototype ``slow_down_speed`` shape)."""
    return 1.0 / (1.0 + math.exp(gain_1pm * (offset_m - distance_m)))


class BehaviorPlanner:
    def __init__(self, cfg: BehaviorConfig) -> None:
        self.cfg = cfg
        self.yield_ = PedestrianYield(cfg.pedestrian_confirm_s, cfg.pedestrian_resume_s)

    def decide(self, inp: BehaviorInput) -> BehaviorDecision:
        cfg = self.cfg
        reasons: list[str] = []
        state = inp.system_state
        pedestrians = [
            o
            for o in inp.objects
            if o.object_class is ObjectClass.PEDESTRIAN and cfg.pedestrian_zone.contains(o.x, o.y)
        ]
        hazards = [
            o
            for o in inp.objects
            if o.object_class in cfg.hazard_classes and cfg.hazard_zone.contains(o.x, o.y)
        ]
        goal_reached = inp.distance_to_goal_m <= cfg.goal_tolerance_m
        fallback = state is SystemState.DEGRADED
        intersection = bool(inp.road_following and inp.road_following.is_intersection)

        if not state.driving:
            self.yield_.reset()
        yield_stop, resumed = (
            self.yield_.update(bool(pedestrians), inp.now) if state.driving else (False, False)
        )

        lateral = LateralSource.TRAJECTORY
        if fallback:
            handover_done = inp.now - inp.state_since >= cfg.road_following_handover_s
            if handover_done and not intersection and inp.road_following is not None:
                lateral = LateralSource.ROAD_FOLLOWING
                reasons.append("rtk lost: camera road following")
            else:
                reasons.append("rtk lost: hand-over / intersection, trajectory steering")

        cruise = min(cfg.cruise_speed_mps, inp.lane_speed_limit_mps)
        mode: LongitudinalMode
        target: float
        if state is SystemState.COMPLETED:
            # hold the vehicle at the destination (the prototype braked while the arrival
            # sound played and then released the brake)
            mode, target = LongitudinalMode.HOLD, 0.0
            reasons.append("destination reached")
        elif not state.engaged and state not in (SystemState.EMERGENCY_STOP, SystemState.FAILED):
            mode, target = LongitudinalMode.DISENGAGED, 0.0
            reasons.append(f"system {state.value}")
        elif state in (SystemState.EMERGENCY_STOP, SystemState.FAILED):
            mode, target = LongitudinalMode.EMERGENCY_STOP, 0.0
            reasons.append(f"system {state.value}")
        elif state in (SystemState.PAUSED, SystemState.REPLANNING) or goal_reached:
            mode, target = LongitudinalMode.HOLD, 0.0
            reasons.append("goal reached" if goal_reached else f"system {state.value}")
        elif state is SystemState.SAFETY_STOP:
            mode, target = LongitudinalMode.STOP, 0.0
            reasons.append("safety stop")
        elif yield_stop:
            mode, target = LongitudinalMode.YIELD_STOP, 0.0
            reasons.append(f"pedestrian in danger zone ({len(pedestrians)})")
        elif fallback:
            # fixed road-following speed; the hazard flag is kept because the prototype
            # still reset its speed filter to the hazard band in this situation
            mode = LongitudinalMode.HAZARD_SLOW if hazards else LongitudinalMode.CRUISE
            target = cfg.road_following_speed_mps
        elif hazards:
            mode, target = LongitudinalMode.HAZARD_SLOW, min(cfg.hazard_speed_mps, cruise)
            reasons.append(f"{len(hazards)} object(s) in hazard zone")
        elif inp.distance_to_goal_m < cfg.goal_slowdown_radius_m:
            mode = LongitudinalMode.GOAL_APPROACH
            target = cruise * goal_speed_factor(inp.distance_to_goal_m)
            reasons.append(f"goal in {inp.distance_to_goal_m:.1f} m")
        else:
            mode, target = LongitudinalMode.CRUISE, cruise

        if resumed:
            reasons.append("pedestrian zone clear: resuming")
        return BehaviorDecision(
            longitudinal=mode,
            lateral=lateral,
            target_speed_mps=target,
            reasons=tuple(reasons),
            distance_to_goal_m=inp.distance_to_goal_m,
            goal_reached=goal_reached,
            hazard_count=len(hazards),
            pedestrian_in_danger_zone=bool(pedestrians),
            road_following_fallback=fallback,
            at_intersection=intersection,
            resumed=resumed,
        )
