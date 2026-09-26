"""Point-of-interest monitor: emits ``poi_entered`` events for area announcements."""

from __future__ import annotations

from collections.abc import Callable

from rtkad.mapping.model import PointOfInterest
from rtkad.msgs.localization import VehicleState
from rtkad.msgs.system import Event, SystemState, SystemStatus
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Module


class PoiMonitor(Module):
    """Announce an area once when the vehicle enters it (prototype VOICE/voice.py, which
    polled a global every 2 s). Silent after arrival (prototype ``is_target``)."""

    name = "poi_monitor"
    critical = False

    def __init__(
        self,
        pois: tuple[PointOfInterest, ...],
        vehicle: Topic[VehicleState],
        system: Topic[SystemStatus],
        publish: Callable[[Event], None],
    ) -> None:
        self.pois = pois
        self.vehicle = vehicle
        self.system = system
        self.publish = publish
        self._current: str | None = None

    def step(self, now: float) -> None:
        vs = self.vehicle.latest()
        status = self.system.latest()
        if vs is None:
            return
        if status is not None and status.state is SystemState.COMPLETED:
            self._current = None
            return
        inside = next((p for p in self.pois if p.contains(vs.pose.x, vs.pose.y)), None)
        if inside is None:
            self._current = None
        elif inside.id != self._current:
            self._current = inside.id
            self.publish(Event(now, "poi_entered", inside.id))
