"""Localization module: drains the GNSS fix queue in order and publishes VehicleState."""

from __future__ import annotations

import logging

from rtkad.common.log import Throttle, get_logger
from rtkad.common.metrics import MetricsRegistry
from rtkad.localization.gnss_localizer import GnssLocalizer
from rtkad.msgs.localization import GnssFix, LocalizationStatus, VehicleState
from rtkad.runtime.bus import BoundedQueue, Topic
from rtkad.runtime.module import Module

log = get_logger(__name__)


class LocalizationModule(Module):
    name = "localization"

    def __init__(
        self,
        localizer: GnssLocalizer,
        fixes: BoundedQueue[GnssFix],
        out: Topic[VehicleState],
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.localizer = localizer
        self.fixes = fixes
        self.out = out
        self.metrics = metrics or MetricsRegistry()
        self._last_status: LocalizationStatus | None = None
        self._throttle = Throttle(5.0)

    def step(self, now: float) -> None:
        for fix in self.fixes.drain():
            self.localizer.process(fix)
        state = self.localizer.with_staleness(now)
        if state is None:
            if self._throttle.ready("nofix")[0]:
                log.info("waiting for the first GNSS fix")
            return
        if state.status is not self._last_status:
            level = logging.INFO if state.status is LocalizationStatus.OK else logging.WARNING
            log.log(
                level,
                "localization %s -> %s (fix quality %s)",
                None if self._last_status is None else self._last_status.value,
                state.status.value,
                state.fix_quality.name,
            )
            self._last_status = state.status
        self.metrics.observe("localization.fix_age", max(0.0, now - state.header.stamp))
        self.out.publish(state)
