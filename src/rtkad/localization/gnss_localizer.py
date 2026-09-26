"""RTK-GNSS localizer.

Processing per fix (the order matches the prototype, the maths is fixed):

1. heading anti-jump limiter: the change towards the new heading is capped at
   ``heading_max_rate_deg_s * dt`` (dt from fix stamps, not wall-clock reads);
2. smoothing: **circular** mean of the last ``heading_smoothing_window`` limited headings
   (the prototype averaged degrees arithmetically, so 359 deg and 1 deg gave 180 deg);
3. compass heading -> MAP yaw, WGS84 -> MAP position, GNSS antenna -> BASE_LINK;
4. quality classification: OK (RTK-grade fix with fresh corrections), DEGRADED (any other
   valid fix), LOST (no fix for ``stale_timeout_s``, evaluated at publication time).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from rtkad.common.frames import FrameId, GeoReference, heading_deg_to_yaw
from rtkad.common.geometry import SE2, angle_diff, circular_mean, normalize_angle
from rtkad.config.schema import LocalizationConfig, MountConfig
from rtkad.msgs.base import Header
from rtkad.msgs.geometry import Accel2D, Pose2D, Twist2D
from rtkad.msgs.localization import FixQuality, GnssFix, LocalizationStatus, VehicleState


@dataclass(frozen=True, slots=True)
class HeadingLimiterResult:
    heading_deg: float
    capped: bool


class HeadingRateLimiter:
    """Caps the heading change rate [deg/s] (prototype anti-jump filter)."""

    def __init__(self, max_rate_deg_s: float) -> None:
        self.max_rate = max_rate_deg_s
        self._prev: float | None = None
        self._prev_t: float | None = None

    def update(self, heading_deg: float, t: float) -> HeadingLimiterResult:
        if self._prev is None or self._prev_t is None:
            out, capped = heading_deg % 360.0, False
        else:
            delta = (heading_deg - self._prev + 180.0) % 360.0 - 180.0
            max_delta = self.max_rate * max(0.0, t - self._prev_t)
            capped = abs(delta) > max_delta
            step = math.copysign(max_delta, delta) if capped else delta
            out = (self._prev + step) % 360.0
        self._prev, self._prev_t = out, t
        return HeadingLimiterResult(out, capped)


class GnssLocalizer:
    """Stateful fix processor (single-threaded)."""

    def __init__(
        self,
        cfg: LocalizationConfig,
        antenna: MountConfig | None = None,
        max_correction_age_s: float = math.inf,
    ) -> None:
        self.cfg = cfg
        self.geo = GeoReference(cfg.origin.lat_deg, cfg.origin.lon_deg)
        self.antenna = antenna or MountConfig()
        self.max_correction_age_s = max_correction_age_s
        self.limiter = HeadingRateLimiter(cfg.heading_max_rate_deg_s)
        self._yaws: deque[float] = deque(maxlen=cfg.heading_smoothing_window)
        self._last: VehicleState | None = None
        self._seq = 0
        self.heading_caps = 0

    @property
    def last_state(self) -> VehicleState | None:
        return self._last

    def classify(self, fix: GnssFix) -> LocalizationStatus:
        if fix.quality in (FixQuality.NO_FIX, FixQuality.UNKNOWN):
            return LocalizationStatus.LOST
        age_ok = fix.correction_age_s is None or fix.correction_age_s < self.max_correction_age_s
        if fix.quality in self.cfg.rtk_qualities and age_ok:
            return LocalizationStatus.OK
        return LocalizationStatus.DEGRADED

    def process(self, fix: GnssFix) -> VehicleState:
        t = fix.header.stamp
        prev = self._last
        if fix.heading_deg is not None:
            limited = self.limiter.update(fix.heading_deg, t)
            self.heading_caps += int(limited.capped)
            self._yaws.append(heading_deg_to_yaw(limited.heading_deg))
        if self._yaws:
            yaw = circular_mean(list(self._yaws))
        elif prev is not None:
            yaw = prev.pose.yaw
        else:
            yaw = 0.0
        ax, ay = self.geo.to_map(fix.lat_deg, fix.lon_deg)
        # T_map_base = T_map_antenna * T_antenna_base ; antenna pose given in BASE_LINK
        antenna_in_base = SE2(
            self.antenna.x_m, self.antenna.y_m, math.radians(self.antenna.yaw_deg)
        )
        base = SE2(ax, ay, yaw).compose(antenna_in_base.inverse())
        speed = fix.speed_mps if fix.speed_mps is not None else (prev.speed if prev else 0.0)
        yaw_rate, accel = 0.0, 0.0
        if prev is not None:
            dt = t - prev.header.stamp
            if dt > 1e-3:
                yaw_rate = angle_diff(yaw, prev.pose.yaw) / dt
                accel = (speed - prev.speed) / dt
        self._seq += 1
        state = VehicleState(
            header=Header(t, FrameId.MAP, self._seq),
            pose=Pose2D(base.x, base.y, normalize_angle(yaw)),
            twist=Twist2D(speed, 0.0, yaw_rate),
            accel=Accel2D(accel, speed * yaw_rate),
            status=self.classify(fix),
            fix_quality=fix.quality,
            lat_deg=fix.lat_deg,
            lon_deg=fix.lon_deg,
        )
        self._last = state
        return state

    def with_staleness(self, now: float) -> VehicleState | None:
        """Last state, downgraded to LOST if no fix arrived within ``stale_timeout_s``."""
        last = self._last
        if last is None:
            return None
        if now - last.header.stamp > self.cfg.stale_timeout_s and (
            last.status is not LocalizationStatus.LOST
        ):
            return replace(last, status=LocalizationStatus.LOST)
        return last


class PoseHistory:
    """Short buffer of vehicle poses for latency compensation (pose at capture time)."""

    def __init__(self, horizon_s: float = 2.0) -> None:
        self.horizon_s = horizon_s
        self._buf: deque[VehicleState] = deque()

    def add(self, state: VehicleState) -> None:
        if self._buf and state.header.stamp <= self._buf[-1].header.stamp:
            return
        self._buf.append(state)
        while self._buf and state.header.stamp - self._buf[0].header.stamp > self.horizon_s:
            self._buf.popleft()

    def pose_at(self, t: float) -> Pose2D | None:
        """Interpolated pose at time ``t`` (clamped to the buffer; None if empty)."""
        if not self._buf:
            return None
        if t <= self._buf[0].header.stamp:
            return self._buf[0].pose
        if t >= self._buf[-1].header.stamp:
            return self._buf[-1].pose
        for a, b in zip(self._buf, list(self._buf)[1:], strict=False):
            ta, tb = a.header.stamp, b.header.stamp
            if ta <= t <= tb:
                w = (t - ta) / (tb - ta) if tb > ta else 0.0
                return Pose2D(
                    a.pose.x + w * (b.pose.x - a.pose.x),
                    a.pose.y + w * (b.pose.y - a.pose.y),
                    normalize_angle(a.pose.yaw + w * angle_diff(b.pose.yaw, a.pose.yaw)),
                )
        return self._buf[-1].pose
