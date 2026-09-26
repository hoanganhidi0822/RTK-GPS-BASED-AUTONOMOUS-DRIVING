"""Characterization tests of the legacy prototype (phase 1 baseline).

These tests pin down the *current* behaviour of the legacy pure functions — including the
defects found during the architecture review — so that every behaviour change made by the
refactoring is deliberate and documented (see docs/legacy_architecture_review.md).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from legacy_support import legacy_frenet, legacy_spline, legacy_stm32

pytestmark = pytest.mark.legacy

LAT0 = 10.8532570333
LON0 = 106.7715131967


def test_legacy_map_frame_is_rotated_enu() -> None:
    """Legacy x/y are (-East, -North): a point north-east of the origin maps to (-, -)."""
    fot = legacy_frenet()
    x, y = fot.lat_lon_to_xy(LAT0 + 1e-4, LON0 + 1e-4)
    assert x < 0.0
    assert y < 0.0
    assert y == pytest.approx(-6371e3 * math.radians(1e-4))


@pytest.mark.parametrize("heading_deg", [0.0, 45.0, 90.0, 184.3, 270.0, 359.0])
def test_legacy_yaw_convention(heading_deg: float) -> None:
    """convert_yaw(h, 90) == (270 - h) mod 360, i.e. ENU yaw (90 - h) rotated by 180 deg."""
    fot = legacy_frenet()
    assert fot.convert_yaw(heading_deg, yaw_offset=90) == pytest.approx((270.0 - heading_deg) % 360)


def test_legacy_obstacle_transform_camera_to_map() -> None:
    """Obstacles are passed as (forward=z_cam, right=x_cam) and mapped with a -y flip."""
    fot = legacy_frenet()
    # vehicle at origin facing +x: an obstacle 10 m ahead and 2 m to the right
    ox, oy = fot.transform_obstacle_to_global(0.0, 0.0, 0.0, 10.0, 2.0)
    assert (ox, oy) == pytest.approx((10.0, -2.0))


def test_legacy_pure_pursuit_sign_convention() -> None:
    """Legacy steering output is in degrees, positive = turn RIGHT, clipped to +-30 deg."""
    fot = legacy_frenet()

    xs = list(np.linspace(0.0, 20.0, 21))
    path = SimpleNamespace(x=xs, y=[0.1 * v for v in xs])  # drifting to the LEFT of +x

    steer, alpha = fot.pure_pursuit_control_frenet(0, 0, path, 0.0, 0.0, 0.0, 4.5, 1.8)
    assert alpha > 0.0
    assert steer < 0.0  # left turn is a negative command in the STM32 convention


def test_legacy_lookahead_skips_exactly_vertical_segments() -> None:
    """Defect: segments with x2 == x1 are skipped, so the lookahead falls back to the path end."""
    fot = legacy_frenet()
    path_x = [0.0] * 30
    path_y = [float(i) for i in range(30)]
    point = fot.find_lookahead_point(0.0, 0.0, 4.5, path_x, path_y)
    assert tuple(point) == (0.0, 29.0)  # should have been (0, 4.5)


def test_legacy_frenet_planner_avoids_obstacle_on_reference() -> None:
    fot = legacy_frenet()
    wx = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    wy = [0.0] * len(wx)
    _, _, _, _, csp = fot.generate_target_course(wx, wy)
    free, _ = fot.frenet_optimal_planning(csp, 0.0, 2.8, 0.0, 0.0, 0.0, np.array([[1e3, 1e3]]))
    blocked, _ = fot.frenet_optimal_planning(csp, 0.0, 2.8, 0.0, 0.0, 0.0, np.array([[12.0, 0.0]]))
    assert free is not None
    assert blocked is not None
    # Defect: the lateral grid np.arange(-1, 4.02, 0.6) does not contain d = 0, so even on a
    # free road the best candidate ends 0.2 m LEFT of the recorded centreline.
    assert free.d[-1] == pytest.approx(0.2, abs=1e-3)
    assert abs(blocked.d[-1]) > 2.0  # clears ROBOT_RADIUS = 2.2 m


def test_legacy_cartesian_to_frenet_lateral_rate_is_actually_the_offset() -> None:
    """Defect: the returned ``d_d`` is the position offset, not a lateral velocity."""
    fot = legacy_frenet()
    _, _, _, _, csp = fot.generate_target_course([0.0, 10.0, 20.0, 30.0], [0.0, 0.0, 0.0, 0.0])
    s, d, d_d, d_dd = fot.cartesian_to_frenet(5.0, 1.5, 0.0, csp)
    assert s == pytest.approx(5.0, abs=0.1)
    assert d == pytest.approx(1.5, abs=1e-6)
    assert d_d == pytest.approx(d)
    assert d_dd == 0.0


def test_legacy_spline_returns_none_outside_domain() -> None:
    sp = legacy_spline().Spline2D([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0])
    assert sp.calc_position(-0.1) == (None, None)
    assert sp.calc_position(sp.s[-1] + 0.1) == (None, None)


def test_legacy_stm32_frame_format() -> None:
    stm = legacy_stm32().STM32
    frame = stm.preprocess(stm.parse_angle(-5), stm.parse_speed(9), stm.parse_brake(0))
    assert frame == "1050090"
    assert stm.preprocess(stm.parse_angle(12), stm.parse_speed(1), stm.parse_brake(1)) == "0120011"


def test_legacy_stm32_float_angle_corrupts_frame() -> None:
    """Defect: the goal-reached branch sends a float angle, producing a malformed frame."""
    stm = legacy_stm32().STM32
    frame = stm.preprocess(stm.parse_angle(-3.25), stm.parse_speed(0), stm.parse_brake(0))
    assert frame == "103.250000"  # 10 characters instead of the 7-character frame
