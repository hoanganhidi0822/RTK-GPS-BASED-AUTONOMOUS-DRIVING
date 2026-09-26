"""Safety monitor: sensor/actuator/module health -> SafetyStatus (every cycle).

Rules (prototype behaviour in brackets):

* GNSS *fresh* = a vehicle state newer than ``localization_timeout_s``
  [the prototype blocked in the serial read instead -> no fail-safe];
* RTK OK = fresh and RTK-grade. When RTK is not OK the camera road-following fallback is
  requested immediately and released only after RTK has been OK continuously for
  ``rtk_recover_hold_s`` [seg_mode with 3 s hysteresis];
* perception OK = a result newer than ``perception_timeout_s`` with a working camera
  [camera_error -> stop];
* actuator OK = the STM32 driver reports a connection;
* failed critical modules (executor health) are reported as faults.
"""

from __future__ import annotations

from rtkad.common.frames import FrameId
from rtkad.config.schema import SafetyConfig
from rtkad.msgs.base import Header
from rtkad.msgs.control import ActuatorStatus
from rtkad.msgs.localization import LocalizationStatus, VehicleState
from rtkad.msgs.perception import PerceptionResult
from rtkad.msgs.system import SafetyStatus

ACTUATOR_STATUS_TIMEOUT_S = 1.0  # actuator status older than this counts as disconnected


class SafetyMonitor:
    def __init__(self, cfg: SafetyConfig) -> None:
        self.cfg = cfg
        self.use_road_following = False
        self._rtk_ok_since: float | None = None
        self._seq = 0

    def evaluate(
        self,
        now: float,
        vehicle: VehicleState | None,
        perception: PerceptionResult | None,
        actuator: ActuatorStatus | None,
        failed_modules: list[str],
    ) -> SafetyStatus:
        c = self.cfg
        faults: list[str] = []
        fresh = vehicle is not None and now - vehicle.header.stamp <= c.localization_timeout_s
        rtk_ok = fresh and vehicle is not None and vehicle.status is LocalizationStatus.OK
        if not fresh:
            faults.append("GNSS: no fresh fix")

        if rtk_ok:
            if self._rtk_ok_since is None:
                self._rtk_ok_since = now
            if self.use_road_following and now - self._rtk_ok_since >= c.rtk_recover_hold_s:
                self.use_road_following = False
        else:
            self._rtk_ok_since = None
            if fresh and c.road_following_fallback:
                self.use_road_following = True
        if fresh and not rtk_ok and not c.road_following_fallback:
            faults.append("RTK lost and road-following fallback disabled")
        loc_available = fresh and (rtk_ok or self.use_road_following)

        perception_ok = True
        if c.require_perception:
            perception_ok = (
                perception is not None
                and perception.camera_ok
                and now - perception.header.stamp <= c.perception_timeout_s
            )
            if not perception_ok:
                faults.append("camera/perception unavailable")

        actuator_ok = True
        if c.require_actuator:
            actuator_ok = (
                actuator is not None
                and actuator.connected
                and now - actuator.header.stamp <= ACTUATOR_STATUS_TIMEOUT_S
            )
            if not actuator_ok:
                faults.append("actuator disconnected")
        faults += [f"module {name} failed" for name in failed_modules]

        self._seq += 1
        return SafetyStatus(
            header=Header(now, FrameId.MAP, self._seq),
            localization_ok=rtk_ok,
            localization_available=loc_available,
            use_road_following=self.use_road_following and fresh,
            perception_ok=perception_ok,
            actuator_ok=actuator_ok,
            faults=tuple(faults),
        )
