from __future__ import annotations

import ast
import math
from types import SimpleNamespace

import numpy as np
import pytest

from legacy_support import REPO_ROOT, legacy_frenet, legacy_stm32
from rtkad.common.errors import ProtocolError
from rtkad.common.frames import FrameId
from rtkad.config.schema import (
    ActuatorConfig,
    ControlConfig,
    LongitudinalConfig,
    RoadFollowingControlConfig,
    VehicleConfig,
)
from rtkad.control.actuation import to_actuator_command
from rtkad.control.controller import ControllerInput, VehicleController
from rtkad.control.filters import LowPassFilter, RateLimiter
from rtkad.control.longitudinal import SpeedLevelController
from rtkad.control.pure_pursuit import PurePursuit
from rtkad.control.road_following import RoadFollowingPid
from rtkad.drivers.stm32 import decode_frame, encode_frame
from rtkad.msgs.base import Header
from rtkad.msgs.control import ControlCommand, ControllerDebug, ControllerStatus
from rtkad.msgs.geometry import Accel2D, Pose2D, Twist2D
from rtkad.msgs.localization import FixQuality, LocalizationStatus, VehicleState
from rtkad.msgs.perception import CarSide, PerceptionResult, RoadFollowingMeasurement
from rtkad.msgs.planning import (
    BehaviorDecision,
    LateralSource,
    LongitudinalMode,
    PlannerDebugInfo,
    PlannerOutput,
    PlannerStatus,
    Trajectory,
)

# --------------------------------------------------------------------------- pure pursuit


@pytest.mark.legacy
def test_pure_pursuit_matches_legacy() -> None:
    fot = legacy_frenet()
    pp = PurePursuit(4.5, 1.8, math.radians(30.0))
    rng = np.random.default_rng(7)
    compared = 0
    for _ in range(200):
        heading = rng.uniform(-math.pi, math.pi)
        curv = rng.uniform(-0.08, 0.08)
        s = np.linspace(0.0, 15.0, 16)
        th = heading + curv * s
        x0, y0 = rng.uniform(-50, 50, 2)
        xs = x0 + np.cumsum(np.cos(th)) - math.cos(th[0])
        ys = y0 + np.cumsum(np.sin(th)) - math.sin(th[0])
        yaw = heading + rng.normal(0.0, 0.2)
        vx, vy = x0 + rng.normal(0, 0.3), y0 + rng.normal(0, 0.3)
        legacy_deg, _ = fot.pure_pursuit_control_frenet(
            0, 0, SimpleNamespace(x=list(xs), y=list(ys)), vx, vy, yaw, 4.5, 1.8
        )
        lp = fot.find_lookahead_point(vx, vy, 4.5, list(xs), list(ys))
        if tuple(lp) == (xs[-1], ys[-1]):
            continue  # legacy fell back to the path end (e.g. near-vertical segment)
        new = pp.compute(vx, vy, yaw, np.column_stack((xs, ys)))
        assert new.steering_rad == pytest.approx(-math.radians(legacy_deg), abs=1e-6)
        compared += 1
    assert compared > 150


def test_pure_pursuit_handles_vertical_path() -> None:
    """Legacy defect: vertical segments were skipped (lookahead = path end)."""
    pp = PurePursuit(4.5, 1.8, math.radians(30.0))
    path = np.column_stack((np.zeros(30), np.arange(30.0)))
    res = pp.compute(0.0, 0.0, math.pi / 2, path)
    assert (res.lookahead_x, res.lookahead_y) == pytest.approx((0.0, 4.5))
    assert res.steering_rad == pytest.approx(0.0)
    left = pp.compute(0.5, 0.0, math.pi / 2, path)  # vehicle right of the path -> steer left
    assert left.steering_rad > 0.0


# --------------------------------------------------------------------------- filters / pid


def test_low_pass_equals_legacy_alpha_at_10hz() -> None:
    alpha = 0.7
    lpf = LowPassFilter(-0.1 / math.log(alpha))
    y_legacy = 0.0
    for u in [10.0, 10.0, -5.0, 3.0, 3.0]:
        y_legacy = alpha * y_legacy + (1 - alpha) * u
        assert lpf.update(u, 0.1) == pytest.approx(y_legacy)


def test_rate_limiter() -> None:
    rl = RateLimiter(2.0)
    assert rl.update(10.0, 0.5) == pytest.approx(1.0)
    assert rl.update(-10.0, 0.25) == pytest.approx(0.5)


def _legacy_pid() -> tuple[dict, SimpleNamespace]:
    path = REPO_ROOT / "OBSTACLES/Segformer/road_segmentation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "PID"]
    clock = SimpleNamespace(now=0.0)
    ns = {
        "np": np,
        "time": SimpleNamespace(time=lambda: clock.now),
        "pre_t": 0.0,
        "error_arr": np.zeros(5),
        "integral": 0,
        "INTEGRAL_LIMIT": 5,
    }
    exec(compile(ast.Module(body=func, type_ignores=[]), str(path), "exec"), ns)
    return ns, clock


@pytest.mark.legacy
def test_road_following_pid_matches_legacy() -> None:
    ns, clock = _legacy_pid()
    pid = RoadFollowingPid(RoadFollowingControlConfig())
    rng = np.random.default_rng(3)
    t = 5.0
    ns["pre_t"] = t
    for _ in range(300):
        t += rng.uniform(0.02, 0.1)
        err = float(rng.normal(0.0, 80.0))
        clock.now = t
        legacy = round(ns["PID"](err, p=0.1, i=0.0001, d=0.013))
        assert pid.update(err, t) == pytest.approx(legacy)


# --------------------------------------------------------------------------- longitudinal


class LegacySpeedLogic:
    """Transcription of the speed handling of main_seg.py (lines 405-591)."""

    def __init__(self) -> None:
        self.speed_filtered = 1.0

    def step(
        self,
        gps: float,
        *,
        hazard: bool,
        dist: float,
        stop: bool,
        seg: bool,
        seg_start: bool,
        resume: bool,
    ) -> int:
        if resume:
            self.speed_filtered = 4
        target = 4 if gps >= 10 else (10 if gps < 8 else 9)
        target = min(target, 10)
        if dist < 8:
            target = min(target, int(8 * (1 / (1 + math.exp(5 - 1 * dist)))))
        if hazard:
            target = 5 if gps > 7.0 else (8.0 if gps < 6.0 else 7.0)
            self.speed_filtered = target
        if seg and seg_start:
            self.speed_filtered = 6
        if stop:
            target = 1
            self.speed_filtered = 1
        elif seg:
            target = 6
        self.speed_filtered = 0.91 * self.speed_filtered + (1 - 0.91) * target
        return int(self.speed_filtered)


@pytest.mark.parametrize("seed", range(4))
def test_speed_level_controller_matches_legacy(seed: int) -> None:
    rng = np.random.default_rng(seed)
    legacy = LegacySpeedLogic()
    ctrl = SpeedLevelController(LongitudinalConfig())
    seg = False
    for _ in range(400):
        gps = float(rng.uniform(0.0, 14.0))
        if min(abs(gps - b) for b in (6.0, 7.0, 8.0, 10.0)) < 1e-3:
            continue
        hazard = bool(rng.random() < 0.2)
        stop = bool(rng.random() < 0.1)
        resume = bool(rng.random() < 0.05) and not stop
        dist = float(rng.choice([100.0, rng.uniform(0.0, 8.0)]))
        was_seg, seg = seg, bool(rng.random() < 0.3) if rng.random() < 0.1 else seg
        expected = legacy.step(
            gps,
            hazard=hazard,
            dist=dist,
            stop=stop,
            seg=seg,
            seg_start=seg and not was_seg,
            resume=resume,
        )
        if stop:
            mode = LongitudinalMode.YIELD_STOP
        elif hazard:
            mode = LongitudinalMode.HAZARD_SLOW
        elif dist < 8:
            mode = LongitudinalMode.GOAL_APPROACH
        else:
            mode = LongitudinalMode.CRUISE
        out = ctrl.update(
            mode, gps / 3.6, 0.1, fallback=seg and not stop, distance_to_goal_m=dist, resumed=resume
        )
        if stop and seg:
            ctrl._in_fallback = True  # legacy keeps seg_mode_start_time while stopped
        assert out.level == expected


def test_speed_modes_without_legacy_equivalent() -> None:
    ctrl = SpeedLevelController(LongitudinalConfig())
    hold = ctrl.update(LongitudinalMode.HOLD, 2.0, 0.1)
    assert (hold.level, hold.brake) == (0, True)
    em = ctrl.update(LongitudinalMode.EMERGENCY_STOP, 2.0, 0.1)
    assert (em.level, em.brake) == (0, True)
    dis = ctrl.update(LongitudinalMode.DISENGAGED, 2.0, 0.1)
    assert (dis.level, dis.brake) == (0, False)


# --------------------------------------------------------------------------- actuation / stm32


@pytest.mark.legacy
@pytest.mark.parametrize("steer", [-35, -12, -1, 0, 1, 7, 35])
@pytest.mark.parametrize("level", [0, 1, 9, 10])
def test_stm32_frames_match_legacy(steer: int, level: int) -> None:
    legacy = legacy_stm32().STM32
    expected = legacy.preprocess(legacy.parse_angle(steer), legacy.parse_speed(level), 0)
    assert encode_frame(steer, level, False) == expected
    assert decode_frame(expected) == (steer, level, False)


def test_stm32_rejects_invalid_values() -> None:
    with pytest.raises(ProtocolError):
        encode_frame(3.25, 0, False)  # type: ignore[arg-type]
    with pytest.raises(ProtocolError):
        encode_frame(40, 0, False)
    with pytest.raises(ProtocolError):
        encode_frame(0, 11, False)


def _command(steer_rad: float, level: int = 9, brake: bool = False) -> ControlCommand:
    return ControlCommand(
        Header(1.0, FrameId.BASE_LINK),
        steer_rad,
        2.5,
        level,
        brake,
        ControllerStatus.OK,
        LongitudinalMode.CRUISE,
        LateralSource.TRAJECTORY,
        ControllerDebug(),
    )


def test_actuation_sign_truncation_and_saturation() -> None:
    cfg = ActuatorConfig()
    left = to_actuator_command(_command(math.radians(10.7)), cfg)
    assert (left.steer_deg, left.speed_level) == (-10, 9)  # left is negative, truncated
    right = to_actuator_command(_command(math.radians(-50.0), level=12), cfg)
    assert (right.steer_deg, right.speed_level) == (35, 10)


# --------------------------------------------------------------------------- controller


def _vs(
    t: float,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    status: LocalizationStatus = LocalizationStatus.OK,
) -> VehicleState:
    return VehicleState(
        Header(t, FrameId.MAP),
        Pose2D(x, y, yaw),
        Twist2D(9.0 / 3.6),
        Accel2D(),
        status,
        FixQuality.RTK_FIXED,
        0.0,
        0.0,
    )


def _planner(
    t: float,
    mode: LongitudinalMode = LongitudinalMode.CRUISE,
    lateral: LateralSource = LateralSource.TRAJECTORY,
    y_off: float = 1.0,
    fallback: bool = False,
) -> PlannerOutput:
    n = 20
    x = np.linspace(0, 19, n)
    traj = Trajectory.from_arrays(
        Header(t, FrameId.MAP),
        x=x,
        y=np.full(n, y_off),
        yaw=np.zeros(n),
        s=x,
        v=np.full(n, 2.5),
        a=np.zeros(n),
        kappa=np.zeros(n),
        t=x / 2.5,
    )
    decision = BehaviorDecision(mode, lateral, 2.5, road_following_fallback=fallback)
    return PlannerOutput(
        Header(t, FrameId.MAP), PlannerStatus.OK, traj, decision, PlannerDebugInfo()
    )


def _controller() -> VehicleController:
    return VehicleController(ControlConfig(), VehicleConfig(), nominal_dt=0.1)


def test_controller_tracks_trajectory() -> None:
    c = _controller()
    cmd = None
    for i in range(20):
        t = 1.0 + 0.1 * i
        cmd = c.compute(ControllerInput(t, _vs(t), _planner(t), None))
    assert cmd is not None
    assert cmd.status is ControllerStatus.OK
    assert cmd.steering_angle_rad > 0.0  # path is 1 m to the left
    assert cmd.debug.cross_track_error_m == pytest.approx(-1.0, abs=1e-6)
    # 9 km/h is inside the cruise band (target level 9); the level filter starts at the
    # stop level 1 and after 2 s is at 9 - 8 exp(-2 / tau) = 7.8 -> truncated to 7
    tau = LongitudinalConfig().level_tau_s
    assert cmd.speed_level == int(9 - 8 * math.exp(-2.0 / tau)) == 7
    assert not cmd.brake


def test_controller_watchdogs() -> None:
    c = _controller()
    stale = c.compute(ControllerInput(5.0, _vs(5.0), _planner(1.0), None))
    assert stale.status is ControllerStatus.TRAJECTORY_STALE
    assert stale.longitudinal_mode is LongitudinalMode.STOP
    assert stale.speed_level == 1
    lost = c.compute(
        ControllerInput(5.1, _vs(5.1, status=LocalizationStatus.LOST), _planner(5.1), None)
    )
    assert lost.status is ControllerStatus.LOCALIZATION_STALE
    none = c.compute(ControllerInput(5.2, _vs(5.2), None, None))
    assert none.status is ControllerStatus.DISENGAGED
    assert (none.speed_level, none.brake) == (0, False)


def test_controller_road_following_fallback() -> None:
    c = _controller()
    road = RoadFollowingMeasurement(425.0, 325.0, 200, False, CarSide.NONE, True)
    cmd = None
    for i in range(10):
        t = 1.0 + 0.1 * i
        perception = PerceptionResult(Header(t, FrameId.BASE_LINK), i, (), t, road, None, True)
        planner = _planner(t, lateral=LateralSource.ROAD_FOLLOWING, fallback=True)
        cmd = c.compute(ControllerInput(t, _vs(t), planner, perception))
    assert cmd is not None
    assert cmd.status is ControllerStatus.FALLBACK_ROAD_FOLLOWING
    assert cmd.steering_angle_rad < 0.0  # road centre is to the right -> steer right
    assert cmd.speed_level == 6
