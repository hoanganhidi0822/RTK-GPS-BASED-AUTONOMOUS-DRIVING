from __future__ import annotations

import pytest

from rtkad.config.schema import BehaviorConfig
from rtkad.msgs.perception import CarSide, DetectedObject, ObjectClass, RoadFollowingMeasurement
from rtkad.msgs.planning import LateralSource, LongitudinalMode
from rtkad.msgs.system import SystemState
from rtkad.planning.behavior import BehaviorInput, BehaviorPlanner, PedestrianYield


def obj(cls: ObjectClass, x: float, y: float) -> DetectedObject:
    return DetectedObject(cls, 0.9, x, y, x, (0, 0, 1, 1))


def inp(now: float, objects=(), state=SystemState.TRACKING, goal=100.0, since=0.0, road=None):
    return BehaviorInput(now, state, since, tuple(objects), road, goal)


def test_pedestrian_yield_debounce_and_resume() -> None:
    y = PedestrianYield(confirm_s=0.01, resume_s=1.5)
    assert y.update(True, 0.0) == (False, False)
    assert y.update(True, 0.1) == (True, False)
    assert y.update(False, 0.2) == (True, False)
    assert y.update(False, 1.0) == (True, False)
    assert y.update(False, 1.7) == (False, True)


def test_pedestrian_returning_restarts_resume_timer() -> None:
    """Prototype defect: the resume timer kept running when the pedestrian came back."""
    y = PedestrianYield(confirm_s=0.01, resume_s=1.5)
    y.update(True, 0.0)
    y.update(True, 0.1)
    y.update(False, 0.2)  # clear -> countdown starts
    y.update(True, 1.0)  # pedestrian back
    y.update(False, 1.1)  # clear again -> countdown restarts here
    assert y.update(False, 1.8)[0]  # prototype would have resumed at 1.7
    assert y.update(False, 2.7) == (False, True)


def test_behavior_priorities() -> None:
    bp = BehaviorPlanner(BehaviorConfig())
    assert bp.decide(inp(0.0)).longitudinal is LongitudinalMode.CRUISE
    hazard = bp.decide(inp(0.1, [obj(ObjectClass.CYCLIST, 6.0, 3.5)]))
    assert hazard.longitudinal is LongitudinalMode.HAZARD_SLOW
    assert hazard.hazard_count == 1
    outside = bp.decide(inp(0.2, [obj(ObjectClass.VEHICLE, 9.0, 0.0)]))
    assert outside.longitudinal is LongitudinalMode.CRUISE
    goal = bp.decide(inp(0.3, goal=6.0))
    assert goal.longitudinal is LongitudinalMode.GOAL_APPROACH
    assert goal.target_speed_mps < BehaviorConfig().cruise_speed_mps
    reached = bp.decide(inp(0.4, goal=2.0))
    assert reached.goal_reached
    assert reached.longitudinal is LongitudinalMode.HOLD


def test_pedestrian_overrides_hazard() -> None:
    bp = BehaviorPlanner(BehaviorConfig())
    ped = [obj(ObjectClass.PEDESTRIAN, 5.0, 1.0)]
    bp.decide(inp(0.0, ped))
    d = bp.decide(inp(0.1, ped))
    assert d.longitudinal is LongitudinalMode.YIELD_STOP
    assert d.pedestrian_in_danger_zone


@pytest.mark.parametrize(
    ("state", "mode"),
    [
        (SystemState.READY, LongitudinalMode.DISENGAGED),
        (SystemState.PAUSED, LongitudinalMode.HOLD),
        (SystemState.REPLANNING, LongitudinalMode.HOLD),
        (SystemState.SAFETY_STOP, LongitudinalMode.STOP),
        (SystemState.EMERGENCY_STOP, LongitudinalMode.EMERGENCY_STOP),
        (SystemState.COMPLETED, LongitudinalMode.DISENGAGED),
    ],
)
def test_system_state_mapping(state: SystemState, mode: LongitudinalMode) -> None:
    assert BehaviorPlanner(BehaviorConfig()).decide(inp(0.0, state=state)).longitudinal is mode


def test_road_following_handover() -> None:
    bp = BehaviorPlanner(BehaviorConfig())
    road = RoadFollowingMeasurement(330.0, 325.0, 200, False, CarSide.NONE, True)
    early = bp.decide(inp(10.5, state=SystemState.DEGRADED, since=10.0, road=road))
    assert early.lateral is LateralSource.TRAJECTORY
    assert early.road_following_fallback
    late = bp.decide(inp(11.2, state=SystemState.DEGRADED, since=10.0, road=road))
    assert late.lateral is LateralSource.ROAD_FOLLOWING
    crossing = RoadFollowingMeasurement(330.0, 325.0, 200, True, CarSide.NONE, True)
    turning = bp.decide(inp(20.0, state=SystemState.DEGRADED, since=10.0, road=crossing))
    assert turning.lateral is LateralSource.TRAJECTORY
    assert turning.at_intersection
