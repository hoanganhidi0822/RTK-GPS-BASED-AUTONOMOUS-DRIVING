from __future__ import annotations

import math

import numpy as np
import pytest

from legacy_support import legacy_frenet, legacy_spline
from rtkad.common.frames import FrameId
from rtkad.common.spline import CubicSpline1D, CubicSpline2D
from rtkad.config.schema import CollisionConfig, FrenetConfig, PlanningConfig
from rtkad.msgs.base import Header, frozen_array
from rtkad.msgs.geometry import Accel2D, Pose2D, Twist2D
from rtkad.msgs.localization import FixQuality, LocalizationStatus, VehicleState
from rtkad.msgs.perception import DetectedObject, ObjectClass, PerceptionResult
from rtkad.msgs.planning import PlannerStatus
from rtkad.msgs.routing import Route
from rtkad.msgs.system import SystemState, SystemStatus
from rtkad.planning.collision import CircleCollisionChecker
from rtkad.planning.frenet.planner import FrenetPlanner, FrenetStart, lateral_offsets
from rtkad.planning.motion_planner import MotionPlanner, PlannerInput
from rtkad.planning.reference_line import ReferenceLine


def random_course(rng: np.random.Generator, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    return np.cumsum(rng.uniform(2, 6, n)), np.cumsum(rng.normal(0, 1.0, n))


@pytest.mark.legacy
def test_spline_matches_legacy_exactly() -> None:
    rng = np.random.default_rng(1)
    x, y = random_course(rng, 120)
    legacy = legacy_spline().Spline2D(list(x), list(y))
    new = CubicSpline2D(x, y)
    s = np.linspace(0.0, new.length, 500)[:-1]  # legacy raises IndexError at s == length
    lx = np.array([legacy.calc_position(v) for v in s])
    nx, ny = new.position(s)
    assert np.allclose(lx[:, 0], nx, atol=1e-9)
    assert np.allclose(lx[:, 1], ny, atol=1e-9)
    assert np.allclose([legacy.calc_yaw(v) for v in s], new.yaw(s), atol=1e-9)
    assert np.allclose([legacy.calc_curvature(v) for v in s], new.curvature(s), atol=1e-9)


def test_spline_domain_and_validation() -> None:
    sp = CubicSpline1D([0.0, 1.0, 2.0], [0.0, 1.0, 0.0])
    assert np.isnan(sp(-0.1))
    assert sp(2.0) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="increasing"):
        CubicSpline1D([0.0, 0.0, 1.0], [0.0, 1.0, 2.0])


@pytest.mark.legacy
@pytest.mark.parametrize("seed", range(6))
def test_frenet_planner_matches_legacy(seed: int) -> None:
    """Golden test: with the legacy lateral grid the new planner selects the same path."""
    fot = legacy_frenet()
    rng = np.random.default_rng(seed)
    planner = FrenetPlanner(FrenetConfig(include_zero_offset=False), CollisionConfig())
    for _ in range(5):
        wx, wy = random_course(rng)
        _, _, _, _, csp = fot.generate_target_course(list(wx), list(wy))
        ref = ReferenceLine(np.column_stack((wx, wy)))
        s0, d0 = rng.uniform(0, 60), rng.uniform(-1, 1)
        dd, ddd = rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)
        obstacles = []
        for _ in range(int(rng.integers(0, 4))):
            ox, oy = csp.calc_position(s0 + rng.uniform(5, 18))
            obstacles.append([ox + rng.normal(0, 1), oy + rng.normal(0, 1)])
        ob = np.array(obstacles) if obstacles else np.array([[1e4, 1e4]])
        legacy_best, legacy_paths = fot.frenet_optimal_planning(csp, s0, 2.8, d0, dd, ddd, ob)
        result = planner.plan(ref, FrenetStart(s0, 2.8, d0, dd, ddd), ob)
        assert result.num_feasible == len(legacy_paths)
        if legacy_best is None:
            assert result.best is None
            continue
        assert result.best is not None
        assert np.allclose(legacy_best.x, result.best.x, atol=1e-6)
        assert np.allclose(legacy_best.y, result.best.y, atol=1e-6)
        assert result.best.cost == pytest.approx(legacy_best.cf, abs=1e-6)


def test_zero_offset_removes_left_bias() -> None:
    ref = ReferenceLine(np.column_stack((np.linspace(0, 80, 17), np.zeros(17))))
    legacy_grid = FrenetPlanner(FrenetConfig(include_zero_offset=False), CollisionConfig())
    fixed = FrenetPlanner(FrenetConfig(), CollisionConfig())
    start = FrenetStart(5.0, 2.8, 0.0, 0.0, 0.0)
    assert 0.0 in lateral_offsets(FrenetConfig())
    a = legacy_grid.plan(ref, start, np.zeros((0, 2))).best
    b = fixed.plan(ref, start, np.zeros((0, 2))).best
    assert a is not None
    assert b is not None
    assert a.lateral_target == pytest.approx(0.2)
    assert b.lateral_target == 0.0
    assert np.allclose(b.y, 0.0, atol=1e-9)


def test_planner_avoids_and_reports_blocked_road() -> None:
    ref = ReferenceLine(np.column_stack((np.linspace(0, 80, 17), np.zeros(17))))
    planner = FrenetPlanner(FrenetConfig(), CollisionConfig())
    start = FrenetStart(0.0, 2.8, 0.0, 0.0, 0.0)
    around = planner.plan(ref, start, np.array([[12.0, 0.0]]))
    assert around.best is not None
    assert around.best.lateral_target > 2.0
    assert around.rejected["collision"] > 0
    wall = np.array([[12.0, d] for d in np.arange(-3.0, 6.0, 0.5)])
    blocked = planner.plan(ref, start, wall)
    assert blocked.best is None
    assert blocked.num_feasible == 0


def test_planner_near_end_of_reference_does_not_crash() -> None:
    ref = ReferenceLine(np.column_stack((np.linspace(0, 20, 5), np.zeros(5))))
    planner = FrenetPlanner(FrenetConfig(), CollisionConfig())
    result = planner.plan(ref, FrenetStart(19.0, 2.8, 0.0, 0.0, 0.0), np.zeros((0, 2)))
    assert result.best is not None
    assert result.best.x[-1] <= 20.0 + 1e-9


def test_collision_checker_ignores_first_quarter() -> None:
    checker = CircleCollisionChecker(CollisionConfig(robot_radius_m=1.0))
    x = np.linspace(0.0, 15.0, 16)[None, :]
    y = np.zeros((1, 16))
    n = np.array([16])
    assert not checker.collides(x, y, n, np.array([[2.0, 0.0]]))[0]  # index 2 < 16 // 4
    assert checker.collides(x, y, n, np.array([[10.0, 0.5]]))[0]
    assert not checker.collides(x, y, np.array([8]), np.array([[10.0, 0.5]]))[0]


def test_reference_line_projection_roundtrip() -> None:
    theta = np.linspace(0, math.pi, 60)
    pts = np.column_stack((30 * np.cos(theta), 30 * np.sin(theta)))
    ref = ReferenceLine(pts)
    s = np.array([10.0, 40.0, 70.0])
    d = np.array([1.0, -0.5, 2.0])
    x, y = ref.frenet_to_cartesian(s, d)
    for i in range(3):
        p = ref.project(float(x[i]), float(y[i]))
        assert p.s == pytest.approx(s[i], abs=0.02)
        assert p.d == pytest.approx(d[i], abs=0.02)


# --------------------------------------------------------------------------- motion planner


def vehicle(x: float, y: float, yaw: float, t: float, status=LocalizationStatus.OK) -> VehicleState:
    return VehicleState(
        Header(t, FrameId.MAP),
        Pose2D(x, y, yaw),
        Twist2D(2.5),
        Accel2D(),
        status,
        FixQuality.RTK_FIXED,
        0.0,
        0.0,
    )


def straight_route() -> Route:
    pts = np.column_stack((np.linspace(0, 100, 51), np.zeros(51)))
    return Route(Header(0.0, FrameId.MAP), "goal", (), frozen_array(pts))


def system(state: SystemState, since: float = 0.0) -> SystemStatus:
    return SystemStatus(Header(0.0, FrameId.MAP), state, state, "test", "goal", since)


def planner_input(now: float, vs, perception=None, state=SystemState.TRACKING) -> PlannerInput:
    return PlannerInput(now, vs, straight_route(), 1, perception, system(state), 0.5)


def test_motion_planner_nominal_cycle() -> None:
    mp = MotionPlanner(PlanningConfig())
    out = mp.plan(planner_input(1.0, vehicle(10.0, 0.3, 0.0, 1.0)))
    assert out.status is PlannerStatus.OK
    assert out.trajectory is not None
    assert out.trajectory.x[0] == pytest.approx(10.0, abs=0.2)
    assert out.debug.frenet_state is not None
    assert out.debug.frenet_state.d == pytest.approx(0.3, abs=1e-3)
    assert out.decision.longitudinal.value == "cruise"
    assert out.debug.planning_time_s < 0.2


def test_motion_planner_uses_capture_time_pose_for_obstacles() -> None:
    mp = MotionPlanner(PlanningConfig())
    # vehicle moved 2.5 m between image capture (t=1.0) and planning (t=2.0)
    mp.plan(planner_input(1.0, vehicle(10.0, 0.0, 0.0, 1.0)))
    obj = DetectedObject(ObjectClass.VEHICLE, 0.9, 12.0, 0.0, 12.0, (0, 0, 1, 1))
    perception = PerceptionResult(Header(1.0, FrameId.BASE_LINK), 1, (obj,), 1.0, None, None, True)
    out = mp.plan(planner_input(1.2, vehicle(12.5, 0.0, 0.0, 1.2), perception))
    assert out.debug.obstacles_xy[0] == pytest.approx((22.0, 0.0), abs=0.3)


def test_motion_planner_failure_modes() -> None:
    mp = MotionPlanner(PlanningConfig())
    lost = mp.plan(planner_input(1.0, vehicle(10.0, 0.0, 0.0, 1.0, LocalizationStatus.LOST)))
    assert lost.status is PlannerStatus.LOCALIZATION_UNAVAILABLE
    stale = mp.plan(planner_input(5.0, vehicle(10.0, 0.0, 0.0, 1.0)))
    assert stale.status is PlannerStatus.LOCALIZATION_UNAVAILABLE
    no_route = MotionPlanner(PlanningConfig()).plan(
        PlannerInput(1.0, vehicle(0, 0, 0, 1.0), None, 0, None, system(SystemState.READY), 0.5)
    )
    assert no_route.status is PlannerStatus.NO_ROUTE
    wall = tuple(
        DetectedObject(ObjectClass.VEHICLE, 0.9, 12.0, float(d), 12.0, (0, 0, 1, 1))
        for d in np.arange(-5.0, 6.0, 0.5)
    )
    perception = PerceptionResult(Header(2.0, FrameId.BASE_LINK), 1, wall, 2.0, None, None, True)
    blocked = mp.plan(planner_input(2.0, vehicle(10.0, 0.0, 0.0, 2.0), perception))
    assert blocked.status is PlannerStatus.NO_FEASIBLE_CANDIDATE
    assert blocked.consecutive_failures == 1
