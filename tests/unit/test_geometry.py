from __future__ import annotations

import math

import numpy as np
import pytest

from rtkad.common.geometry import (
    SE2,
    angle_diff,
    circular_mean,
    discrete_curvature,
    normalize_angle,
    polyline_arc_length,
    project_to_polyline,
    remove_consecutive_duplicates,
    segment_circle_intersection,
)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi, math.pi),
        (-math.pi, math.pi),
        (3 * math.pi, math.pi),
        (7.0, 7.0 - 2 * math.pi),
    ],
)
def test_normalize_angle_scalar(angle: float, expected: float) -> None:
    assert normalize_angle(angle) == pytest.approx(expected)


def test_normalize_angle_array_matches_scalar() -> None:
    angles = np.linspace(-20.0, 20.0, 401)
    out = normalize_angle(angles)
    assert np.all(out > -math.pi)
    assert np.all(out <= math.pi)
    assert np.allclose(out, [normalize_angle(float(a)) for a in angles])


def test_angle_diff_wraps() -> None:
    assert angle_diff(math.radians(179), math.radians(-179)) == pytest.approx(math.radians(-2))


def test_circular_mean_handles_north_wrap() -> None:
    """The legacy arithmetic mean of (359, 1) degrees is 180 -> yaw flip (finding C4)."""
    headings = np.radians([359.0, 1.0, 359.0, 1.0, 0.0])
    assert abs(circular_mean(headings)) < 1e-9
    assert np.mean(np.degrees(headings)) == pytest.approx(144.0)


def test_circular_mean_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        circular_mean([])


def test_se2_compose_inverse_roundtrip() -> None:
    a = SE2(1.0, -2.0, 0.7)
    b = SE2(-0.3, 4.0, -2.1)
    ident = a.compose(a.inverse())
    assert (ident.x, ident.y, ident.yaw) == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    p = np.array([[1.0, 2.0], [-3.0, 0.5]])
    assert np.allclose(a.compose(b).apply(p), a.apply(b.apply(p)))


def test_polyline_projection_left_is_positive() -> None:
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    s = polyline_arc_length(xy)
    proj = project_to_polyline(xy, s, (12.0, 1.5))
    assert proj.s == pytest.approx(12.0)
    assert proj.lateral == pytest.approx(1.5)
    assert proj.segment_index == 1
    right = project_to_polyline(xy, s, (3.0, -2.0))
    assert right.lateral == pytest.approx(-2.0)


def test_polyline_projection_window_disambiguates_loops() -> None:
    """Out-and-back route: the global nearest point is on the wrong leg."""
    out_leg = np.column_stack((np.linspace(0, 50, 51), np.zeros(51)))
    back_leg = np.column_stack((np.linspace(50, 0, 51), np.full(51, 1.0)))
    xy = np.vstack((out_leg, back_leg[1:]))
    s = polyline_arc_length(xy)
    point = (10.0, 0.6)  # closer to the return leg (y = 1)
    global_proj = project_to_polyline(xy, s, point)
    windowed = project_to_polyline(xy, s, point, s_hint=9.5, window=10.0)
    assert global_proj.s > 80.0
    assert windowed.s == pytest.approx(10.0)


def test_segment_circle_intersection() -> None:
    ts = segment_circle_intersection((0.0, 0.0), (10.0, 0.0), (0.0, 0.0), 4.5)
    assert ts == pytest.approx([0.45])
    vertical = segment_circle_intersection((0.0, 0.0), (0.0, 10.0), (0.0, 0.0), 4.5)
    assert vertical == pytest.approx([0.45])
    assert segment_circle_intersection((0.0, 5.0), (10.0, 5.0), (0.0, 0.0), 4.5) == []


def test_discrete_curvature_of_circle() -> None:
    theta = np.linspace(0.0, math.pi, 50)
    xy = np.column_stack((10.0 * np.cos(theta), 10.0 * np.sin(theta)))  # CCW = left turn
    k = discrete_curvature(xy)
    assert np.allclose(k, 0.1, rtol=1e-3)


def test_remove_consecutive_duplicates() -> None:
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1e-5], [2.0, 0.0]])
    assert len(remove_consecutive_duplicates(xy)) == 3
