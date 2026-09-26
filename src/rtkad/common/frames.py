"""Coordinate frames and explicit transforms between them.

Conventions (REP-103 / ISO 8855 style, all SI):

``WGS84``
    Geodetic latitude/longitude in **degrees** (GNSS output, map files).
``MAP``
    Local East-North-Up tangent plane around a fixed :class:`GeoReference` origin.
    ``x`` = East [m], ``y`` = North [m], ``yaw`` counter-clockwise from East [rad].
``BASE_LINK``
    Vehicle body frame at the vehicle reference point (the pure-pursuit rear-axle point).
    ``x`` forward, ``y`` left [m]. Positive steering angle = turn left.
``GNSS_ANTENNA``
    Antenna phase centre; offset from ``BASE_LINK`` given in the vehicle config.
``CAMERA``
    OpenCV optical frame: ``x`` right, ``y`` down, ``z`` forward [m].
``LEGACY_MAP``
    The frame used by the prototype: ``x = -East``, ``y = -North`` around the same origin,
    ``yaw_legacy = yaw_map + pi``. Only used to compare with legacy logs/tests.

Compass headings (GNSS) are **degrees clockwise from true north**; they are converted to
``MAP`` yaw exactly once, in the localization module, with :func:`heading_deg_to_yaw`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike

from rtkad.common.geometry import SE2, FloatArray, normalize_angle

EARTH_RADIUS_M = 6371e3  # mean Earth radius used by the equirectangular projection [m]


class FrameId(str, Enum):
    WGS84 = "wgs84"
    MAP = "map"
    BASE_LINK = "base_link"
    GNSS_ANTENNA = "gnss_antenna"
    CAMERA = "camera"
    LEGACY_MAP = "legacy_map"


@dataclass(frozen=True, slots=True)
class GeoReference:
    """Origin of the ``MAP`` frame and the WGS84 <-> MAP projection.

    The projection is equirectangular (local tangent plane approximation). Over the campus
    (< 1 km) its error is below a millimetre compared to a full ENU conversion, and it is the
    projection the recorded maps were created with.
    """

    lat0_deg: float
    lon0_deg: float

    def __post_init__(self) -> None:
        if not (-90.0 < self.lat0_deg < 90.0) or not (-180.0 <= self.lon0_deg <= 180.0):
            raise ValueError(f"invalid geo reference {self.lat0_deg}, {self.lon0_deg}")

    @property
    def _cos_lat0(self) -> float:
        return math.cos(math.radians(self.lat0_deg))

    def to_map(self, lat_deg: float, lon_deg: float) -> tuple[float, float]:
        """WGS84 degrees -> MAP (east, north) metres."""
        east = EARTH_RADIUS_M * math.radians(lon_deg - self.lon0_deg) * self._cos_lat0
        north = EARTH_RADIUS_M * math.radians(lat_deg - self.lat0_deg)
        return east, north

    def to_map_array(self, lat_lon_deg: ArrayLike) -> FloatArray:
        """Vectorised WGS84 ``(N, 2)`` [lat, lon] degrees -> MAP ``(N, 2)`` [east, north] m."""
        ll = np.asarray(lat_lon_deg, dtype=np.float64).reshape(-1, 2)
        east = EARTH_RADIUS_M * np.radians(ll[:, 1] - self.lon0_deg) * self._cos_lat0
        north = EARTH_RADIUS_M * np.radians(ll[:, 0] - self.lat0_deg)
        return np.column_stack((east, north))

    def to_wgs84(self, east: float, north: float) -> tuple[float, float]:
        """MAP metres -> WGS84 (lat, lon) degrees."""
        lat = self.lat0_deg + math.degrees(north / EARTH_RADIUS_M)
        lon = self.lon0_deg + math.degrees(east / (EARTH_RADIUS_M * self._cos_lat0))
        return lat, lon


def heading_deg_to_yaw(heading_deg: float) -> float:
    """Compass heading [deg, clockwise from north] -> MAP yaw [rad, CCW from east]."""
    return normalize_angle(math.radians(90.0 - heading_deg))


def yaw_to_heading_deg(yaw: float) -> float:
    """MAP yaw [rad] -> compass heading [deg] in ``[0, 360)``."""
    return (90.0 - math.degrees(yaw)) % 360.0


def map_to_legacy(x: float, y: float, yaw: float) -> tuple[float, float, float]:
    """MAP pose -> prototype ``LEGACY_MAP`` pose (180 deg rotation about the origin)."""
    return -x, -y, normalize_angle(yaw + math.pi)


def legacy_to_map(x: float, y: float, yaw: float) -> tuple[float, float, float]:
    """``LEGACY_MAP`` pose -> MAP pose (the transform is its own inverse)."""
    return map_to_legacy(x, y, yaw)


def camera_to_base_link(points_camera: ArrayLike, camera_in_base: SE2 | None = None) -> FloatArray:
    """Camera optical-frame points ``(N, 3)`` [x_right, y_down, z_forward] -> ``BASE_LINK``
    ``(N, 2)`` [x_forward, y_left], for a camera looking along the vehicle x axis.

    ``camera_in_base`` is the planar mounting pose of the camera in ``BASE_LINK``
    (``None`` = identity, which is what the prototype assumed).
    """
    p = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    body = np.column_stack((p[:, 2], -p[:, 0]))
    return body if camera_in_base is None else camera_in_base.apply(body)


def base_link_to_map(points_base: ArrayLike, vehicle_pose: SE2) -> FloatArray:
    """``BASE_LINK`` points ``(N, 2)`` -> MAP using the vehicle pose ``T_map_base``."""
    return vehicle_pose.apply(np.asarray(points_base, dtype=np.float64).reshape(-1, 2))


def map_to_base_link(points_map: ArrayLike, vehicle_pose: SE2) -> FloatArray:
    """MAP points ``(N, 2)`` -> ``BASE_LINK`` using the vehicle pose ``T_map_base``."""
    return vehicle_pose.inverse().apply(np.asarray(points_map, dtype=np.float64).reshape(-1, 2))
