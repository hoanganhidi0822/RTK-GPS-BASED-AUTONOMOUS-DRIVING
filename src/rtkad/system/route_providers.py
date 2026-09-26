"""Route providers used by the system manager."""

from __future__ import annotations

from pathlib import Path

from rtkad.common.frames import GeoReference
from rtkad.msgs.localization import VehicleState
from rtkad.msgs.routing import Route
from rtkad.routing.router import LaneGraphRouter, route_from_waypoint_file


class LaneGraphRouteProvider:
    def __init__(self, router: LaneGraphRouter) -> None:
        self.router = router

    def plan(self, vehicle: VehicleState, destination: str, now: float) -> Route:
        p = vehicle.pose
        return self.router.plan(p.x, p.y, p.yaw, destination, now)


class WaypointFileRouteProvider:
    """Legacy mode: any destination drives the configured merged waypoint file."""

    def __init__(self, path: Path, geo: GeoReference) -> None:
        self.path = path
        self.geo = geo

    def plan(self, vehicle: VehicleState, destination: str, now: float) -> Route:
        return route_from_waypoint_file(self.path, self.geo, (vehicle.pose.x, vehicle.pose.y), now)
