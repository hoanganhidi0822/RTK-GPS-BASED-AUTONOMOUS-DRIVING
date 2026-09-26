"""Read-only query API over an :class:`~rtkad.mapping.model.HDMap`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import MapQueryFailure
from rtkad.common.geometry import PolylineProjection, angle_diff
from rtkad.mapping.model import (
    Destination,
    HDMap,
    Lane,
    ParkingSlot,
    PointOfInterest,
    StopLine,
)


@dataclass(frozen=True, slots=True)
class LaneMatch:
    lane: Lane
    projection: PolylineProjection
    heading_error: float  # |vehicle yaw - lane heading| [rad], 0 if no yaw was given

    @property
    def distance(self) -> float:
        return self.projection.distance


class MapQuery:
    def __init__(self, hd_map: HDMap) -> None:
        self.map = hd_map
        # axis-aligned bounding boxes for cheap pre-filtering
        self._bbox: dict[str, NDArray[np.float64]] = {
            lane_id: np.concatenate((lane.centerline.min(axis=0), lane.centerline.max(axis=0)))
            for lane_id, lane in hd_map.lanes.items()
        }

    # ------------------------------------------------------------------ lanes
    def lane(self, lane_id: str) -> Lane:
        try:
            return self.map.lanes[lane_id]
        except KeyError:
            raise MapQueryFailure(f"unknown lane {lane_id}") from None

    def get_lane_centerline(self, lane_id: str) -> NDArray[np.float64]:
        return self.lane(lane_id).centerline

    def get_successor_lanes(self, lane_id: str) -> tuple[Lane, ...]:
        self.lane(lane_id)
        return tuple(self.map.lanes[i] for i in self.map.successors.get(lane_id, ()))

    def get_predecessor_lanes(self, lane_id: str) -> tuple[Lane, ...]:
        self.lane(lane_id)
        return tuple(self.map.lanes[i] for i in self.map.predecessors.get(lane_id, ()))

    def get_speed_limit(self, lane_id: str, s: float | None = None) -> float:
        """Speed limit [m/s] (lanes currently carry a single value)."""
        return self.lane(lane_id).speed_limit_mps

    def project_to_lane(
        self,
        lane_id: str,
        x: float,
        y: float,
        *,
        s_hint: float | None = None,
        window: float | None = None,
    ) -> PolylineProjection:
        return self.lane(lane_id).project(x, y, s_hint, window)

    def get_lanes_near(
        self,
        x: float,
        y: float,
        radius: float,
        yaw: float | None = None,
        max_heading_error: float = math.pi,
    ) -> list[LaneMatch]:
        """All lanes within ``radius`` [m], optionally direction-compatible with ``yaw``,
        sorted by distance."""
        out: list[LaneMatch] = []
        for lane_id, lane in self.map.lanes.items():
            bb = self._bbox[lane_id]
            if x < bb[0] - radius or x > bb[2] + radius or y < bb[1] - radius or y > bb[3] + radius:
                continue
            proj = lane.project(x, y)
            if proj.distance > radius:
                continue
            herr = 0.0 if yaw is None else abs(angle_diff(yaw, proj.heading))
            if herr > max_heading_error:
                continue
            out.append(LaneMatch(lane, proj, herr))
        out.sort(key=lambda m: (m.distance, m.heading_error))
        return out

    def get_nearest_lane(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        *,
        max_distance: float = 10.0,
        max_heading_error: float = math.radians(60.0),
    ) -> LaneMatch:
        """Closest lane whose direction matches ``yaw`` (if given). Raises MapQueryFailure."""
        matches = self.get_lanes_near(x, y, max_distance, yaw, max_heading_error)
        if not matches:
            raise MapQueryFailure(
                f"no lane within {max_distance:.1f} m of ({x:.1f}, {y:.1f})"
                + ("" if yaw is None else f" aligned with yaw {math.degrees(yaw):.0f} deg")
            )
        return matches[0]

    # ------------------------------------------------------------------ places
    def get_destination(self, key: str) -> Destination:
        try:
            return self.map.destinations[key]
        except KeyError:
            known = sorted(self.map.destinations)
            raise MapQueryFailure(f"unknown destination '{key}' (known: {known})") from None

    def lanes_ending_at(self, node_id: str) -> tuple[Lane, ...]:
        return tuple(lane for lane in self.map.lanes.values() if lane.to_node == node_id)

    def get_parking_slots(self) -> tuple[ParkingSlot, ...]:
        return tuple(self.map.parking_slots.values())

    def get_parking_slot(self, slot_id: str) -> ParkingSlot:
        try:
            return self.map.parking_slots[slot_id]
        except KeyError:
            raise MapQueryFailure(f"unknown parking slot {slot_id}") from None

    def get_stop_lines(self, lane_id: str) -> tuple[StopLine, ...]:
        return tuple(sl for sl in self.map.stop_lines if sl.lane_id == lane_id)

    def get_pois_at(self, x: float, y: float) -> tuple[PointOfInterest, ...]:
        return tuple(p for p in self.map.pois if p.contains(x, y))
