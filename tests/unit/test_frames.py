from __future__ import annotations

import math

import numpy as np
import pytest

from legacy_support import legacy_frenet
from rtkad.common.frames import (
    GeoReference,
    camera_to_base_link,
    heading_deg_to_yaw,
    legacy_to_map,
    map_to_base_link,
    map_to_legacy,
    yaw_to_heading_deg,
)
from rtkad.common.geometry import SE2, normalize_angle

REF = GeoReference(10.8532570333, 106.7715131967)


def test_geo_roundtrip() -> None:
    lat, lon = 10.8514838933, 106.7713101400
    e, n = REF.to_map(lat, lon)
    assert REF.to_wgs84(e, n) == pytest.approx((lat, lon), abs=1e-11)
    arr = REF.to_map_array([[lat, lon], [REF.lat0_deg, REF.lon0_deg]])
    assert arr[0] == pytest.approx((e, n))
    assert arr[1] == pytest.approx((0.0, 0.0))


def test_map_frame_is_legacy_frame_rotated_by_pi() -> None:
    """Legacy (x, y) == -(east, north): the new MAP frame is plain ENU."""
    fot = legacy_frenet()
    lat, lon = 10.8522319567, 106.7713931800
    e, n = REF.to_map(lat, lon)
    lx, ly = fot.lat_lon_to_xy(lat, lon)
    assert (lx, ly) == pytest.approx((-e, -n), abs=1e-9)
    assert map_to_legacy(e, n, 0.3)[:2] == pytest.approx((lx, ly))
    assert legacy_to_map(*map_to_legacy(e, n, 0.3)) == pytest.approx((e, n, 0.3))


@pytest.mark.parametrize("heading", [0.0, 10.0, 90.0, 184.3, 270.0, 359.9])
def test_heading_conversion_matches_legacy_yaw(heading: float) -> None:
    fot = legacy_frenet()
    yaw = heading_deg_to_yaw(heading)
    legacy_yaw = math.radians(fot.convert_yaw(heading, yaw_offset=90))
    assert normalize_angle(legacy_yaw - (yaw + math.pi)) == pytest.approx(0.0, abs=1e-9)
    assert yaw_to_heading_deg(yaw) == pytest.approx(heading % 360.0)


def test_heading_directions() -> None:
    assert heading_deg_to_yaw(0.0) == pytest.approx(math.pi / 2)  # north
    assert heading_deg_to_yaw(90.0) == pytest.approx(0.0)  # east


def test_camera_to_base_link_matches_legacy_obstacle_transform() -> None:
    fot = legacy_frenet()
    x_cam, z_cam = 1.3, 7.0  # 1.3 m right, 7 m ahead
    base = camera_to_base_link([[x_cam, 0.0, z_cam]])[0]
    assert tuple(base) == pytest.approx((7.0, -1.3))
    # full chain against the legacy map transform (legacy frame = MAP rotated by pi)
    pose_map = SE2(12.0, -40.0, 0.4)
    obj_map = pose_map.apply(base)
    lx, ly, lyaw = map_to_legacy(pose_map.x, pose_map.y, pose_map.yaw)
    legacy_obj = fot.transform_obstacle_to_global(lx, ly, lyaw, z_cam, x_cam)
    assert map_to_legacy(obj_map[0], obj_map[1], 0.0)[:2] == pytest.approx(legacy_obj)


def test_map_to_base_link_inverse() -> None:
    pose = SE2(5.0, 5.0, math.pi / 2)
    pts = np.array([[5.0, 8.0]])
    assert map_to_base_link(pts, pose)[0] == pytest.approx((3.0, 0.0))
