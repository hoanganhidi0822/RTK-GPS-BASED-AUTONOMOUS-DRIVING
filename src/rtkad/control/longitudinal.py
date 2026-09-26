"""Longitudinal control: behaviour mode + GNSS speed -> open-loop throttle level.

The STM32 board takes a dimensionless "speed level" (0..10), not a speed set-point, and no
throttle characterisation of the cart exists. The prototype therefore regulated speed with
bang-bang bands on the measured GNSS speed; this class reproduces that regulator exactly
(bands, filter, bypasses and resets) behind a typed interface, so a calibrated speed PI
controller can replace it without touching the planner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rtkad.config.schema import LongitudinalConfig, Rounding
from rtkad.control.filters import LowPassFilter
from rtkad.msgs.planning import LongitudinalMode

MPS_TO_KMH = 3.6


@dataclass(frozen=True, slots=True)
class LongitudinalOutput:
    level: int  # throttle level sent to the actuator
    brake: bool
    target_level: float  # unfiltered request
    filtered_level: float


class SpeedLevelController:
    def __init__(self, cfg: LongitudinalConfig) -> None:
        self.cfg = cfg
        self.filter = LowPassFilter(cfg.level_tau_s, initial=float(cfg.stop_level))
        self._in_fallback = False

    def goal_cap(self, distance_m: float) -> int:
        """Prototype ``slow_down_speed``: int(max * sigmoid(gain * (d - offset)))."""
        c = self.cfg
        return int(
            c.goal_cap_max_level
            / (1.0 + math.exp(c.goal_cap_gain_1pm * (c.goal_cap_offset_m - distance_m)))
        )

    def _quantize(self, value: float) -> int:
        q = int(value) if self.cfg.rounding is Rounding.TRUNCATE else round(value)
        return max(0, min(10, q))

    def update(
        self,
        mode: LongitudinalMode,
        speed_mps: float,
        dt: float,
        *,
        fallback: bool = False,
        distance_to_goal_m: float = math.inf,
        resumed: bool = False,
    ) -> LongitudinalOutput:
        c = self.cfg
        f = self.filter
        if mode is LongitudinalMode.DISENGAGED:
            f.reset(float(c.stop_level))  # prototype starts from speed_filtered = 1
            self._in_fallback = False
            return LongitudinalOutput(0, False, 0.0, 0.0)
        if mode is LongitudinalMode.HOLD:
            f.reset(float(c.stop_level))
            return LongitudinalOutput(0, True, 0.0, 0.0)
        if mode is LongitudinalMode.EMERGENCY_STOP:
            f.reset(float(c.emergency_level))
            return LongitudinalOutput(c.emergency_level, True, 0.0, 0.0)
        if mode in (LongitudinalMode.STOP, LongitudinalMode.YIELD_STOP):
            f.reset(float(c.stop_level))
            return LongitudinalOutput(c.stop_level, c.stop_brake, float(c.stop_level), f.value)

        speed_kmh = speed_mps * MPS_TO_KMH
        if resumed:
            f.reset(float(c.resume_level))
        if fallback:
            if mode is LongitudinalMode.HAZARD_SLOW:
                f.reset(float(c.hazard_band.level(speed_kmh)))
            if not self._in_fallback:
                f.reset(float(c.road_following_level))
            target = float(c.road_following_level)
        elif mode is LongitudinalMode.HAZARD_SLOW:
            target = float(c.hazard_band.level(speed_kmh))
            f.reset(target)  # prototype bypasses the filter in the hazard zone
        elif mode is LongitudinalMode.GOAL_APPROACH:
            target = float(min(c.cruise_band.level(speed_kmh), self.goal_cap(distance_to_goal_m)))
        else:
            target = float(c.cruise_band.level(speed_kmh))
        self._in_fallback = fallback
        value = f.update(target, dt)
        return LongitudinalOutput(self._quantize(value), False, target, value)
