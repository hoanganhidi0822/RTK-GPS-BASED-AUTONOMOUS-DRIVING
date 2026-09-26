"""GNSS measurements and the vehicle state estimate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rtkad.msgs.base import Header
from rtkad.msgs.geometry import Accel2D, Pose2D, Twist2D


class FixQuality(Enum):
    """GNSS solution type (NMEA GGA fix quality / receiver INS status)."""

    NO_FIX = 0
    SINGLE = 1
    DGPS = 2
    RTK_FIXED = 4
    RTK_FLOAT = 5
    INS_FUSION = 6  # RTK + INS dead-reckoning fusion (Sino M900 "RTK INS Fusion")
    UNKNOWN = -1

    @classmethod
    def from_code(cls, code: int | None) -> FixQuality:
        if code is None:
            return cls.UNKNOWN
        for member in cls:
            if member.value == code:
                return member
        return cls.UNKNOWN


@dataclass(frozen=True, slots=True)
class GnssFix:
    """One complete GNSS epoch as delivered by the receiver (frame ``WGS84``)."""

    header: Header  # stamp = reception time of the epoch
    lat_deg: float
    lon_deg: float
    heading_deg: float | None  # dual-antenna / INS heading, clockwise from north [deg]
    speed_mps: float | None  # ground speed [m/s] (receiver reports km/h, converted in driver)
    quality: FixQuality
    satellites: int | None = None
    correction_age_s: float | None = None  # age of differential corrections [s]
    hdop: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None


class LocalizationStatus(Enum):
    OK = "ok"  # RTK-grade solution, fresh
    DEGRADED = "degraded"  # solution available but not RTK-grade (float/single/DGPS)
    LOST = "lost"  # no fresh solution


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Kinematic state of the vehicle reference point in the ``MAP`` frame."""

    header: Header
    pose: Pose2D  # BASE_LINK origin in MAP [m, m, rad]
    twist: Twist2D  # body-frame velocity [m/s, m/s, rad/s]
    accel: Accel2D
    status: LocalizationStatus
    fix_quality: FixQuality
    lat_deg: float
    lon_deg: float

    @property
    def speed(self) -> float:
        """Longitudinal speed [m/s]."""
        return self.twist.vx
