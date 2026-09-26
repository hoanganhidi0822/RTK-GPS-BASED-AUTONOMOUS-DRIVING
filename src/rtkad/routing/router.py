"""Lane-level global router.

``plan(x, y, yaw, destination)``:

1. **Start matching** – the closest lane within ``start_search_radius_m`` whose direction
   matches the vehicle heading (so a vehicle on the right-hand lane is never routed along the
   opposite lane, which the prototype could do).
2. **Search** – A* over lanes. Edge cost = lane length, heuristic = straight-line distance
   from a lane end to the closest goal-lane end (admissible). Goal lanes are the lanes ending
   at the destination node.
3. **Approximate goal** – if no goal lane is reachable, the reachable lane end closest to the
   destination node within ``goal_snap_radius_m`` is used and the route is flagged
   ``approximate_goal`` (e.g. a partially recorded lane).
4. **Assembly** – centreline pieces are concatenated (starting ``start_backtrack_m`` behind
   the vehicle projection) into the reference polyline consumed by the planner.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rtkad.common.errors import MapQueryFailure, RoutingFailure
from rtkad.common.frames import FrameId, GeoReference
from rtkad.common.geometry import polyline_arc_length, remove_consecutive_duplicates
from rtkad.mapping.io import read_latlon_file
from rtkad.mapping.model import Lane
from rtkad.mapping.query import MapQuery
from rtkad.msgs.base import Header, frozen_array
from rtkad.msgs.routing import Route, RouteSegment

START_BACKTRACK_M = 2.0  # route starts this far behind the vehicle projection [m]
JUNCTION_MERGE_TOL_M = 0.05  # consecutive route points closer than this are merged [m]


@dataclass(frozen=True, slots=True)
class RouterConfig:
    start_search_radius_m: float = 10.0
    start_max_heading_error_rad: float = math.radians(60.0)
    goal_snap_radius_m: float = 40.0


class LaneGraphRouter:
    def __init__(self, query: MapQuery, config: RouterConfig | None = None) -> None:
        self.query = query
        self.cfg = config or RouterConfig()

    def plan(self, x: float, y: float, yaw: float, destination: str, stamp: float = 0.0) -> Route:
        try:
            dest = self.query.get_destination(destination)
            start = self.query.get_nearest_lane(
                x,
                y,
                yaw,
                max_distance=self.cfg.start_search_radius_m,
                max_heading_error=self.cfg.start_max_heading_error_rad,
            )
        except MapQueryFailure as exc:
            raise RoutingFailure(str(exc), module="routing") from exc

        hd = self.query.map
        goal_node = hd.nodes[dest.node_id]
        goal_lanes = {lane.id for lane in self.query.lanes_ending_at(dest.node_id)}
        start_lane, s0 = start.lane, start.projection.s
        warnings: list[str] = []

        if start_lane.id in goal_lanes:
            lane_ids = [start_lane.id]
            approximate = False
        else:
            path = self._astar(start_lane, goal_lanes)
            approximate = path is None
            if path is None:
                path = self._closest_reachable(start_lane, (goal_node.x, goal_node.y))
                if path is None:
                    raise RoutingFailure(
                        f"destination '{destination}' is not reachable from lane "
                        f"{start_lane.id}",
                        module="routing",
                    )
                end = hd.lanes[path[-1]].end
                dist = math.hypot(end[0] - goal_node.x, end[1] - goal_node.y)
                warnings.append(
                    f"approximate goal: route ends {dist:.1f} m from node {goal_node.id}"
                )
            lane_ids = path

        segments = []
        pieces: list[NDArray[np.float64]] = []
        for i, lane_id in enumerate(lane_ids):
            lane = hd.lanes[lane_id]
            s_start = max(0.0, s0 - START_BACKTRACK_M) if i == 0 else 0.0
            segments.append(RouteSegment(lane_id, s_start, lane.length))
            pieces.append(lane.slice(s_start, lane.length))
        points = remove_consecutive_duplicates(np.vstack(pieces), JUNCTION_MERGE_TOL_M)
        if len(points) < 2:
            raise RoutingFailure("route is degenerate (vehicle already at the goal)")
        return Route(
            Header(stamp, FrameId.MAP),
            destination,
            tuple(segments),
            frozen_array(points),
            approximate_goal=approximate,
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------ search
    def _astar(self, start: Lane, goals: set[str]) -> list[str] | None:
        if not goals:
            return None
        hd = self.query.map
        goal_ends = np.array([hd.lanes[g].end for g in goals])

        def h(lane_id: str) -> float:
            ex, ey = hd.lanes[lane_id].end
            return float(np.min(np.hypot(goal_ends[:, 0] - ex, goal_ends[:, 1] - ey)))

        counter = itertools.count()
        best = {start.id: 0.0}
        parent: dict[str, str | None] = {start.id: None}
        heap = [(h(start.id), next(counter), start.id)]
        while heap:
            _, _, lane_id = heapq.heappop(heap)
            if lane_id in goals:
                return self._unwind(parent, lane_id)
            for nxt in hd.successors.get(lane_id, ()):
                cost = best[lane_id] + hd.lanes[nxt].length
                if cost < best.get(nxt, math.inf):
                    best[nxt] = cost
                    parent[nxt] = lane_id
                    heapq.heappush(heap, (cost + h(nxt), next(counter), nxt))
        return None

    def _closest_reachable(self, start: Lane, goal_xy: tuple[float, float]) -> list[str] | None:
        """Among lanes reachable from ``start``, the one whose end is closest to the goal."""
        hd = self.query.map
        parent: dict[str, str | None] = {start.id: None}
        frontier = [start.id]
        while frontier:
            nxt_frontier = []
            for lane_id in frontier:
                for nxt in hd.successors.get(lane_id, ()):
                    if nxt not in parent:
                        parent[nxt] = lane_id
                        nxt_frontier.append(nxt)
            frontier = nxt_frontier
        best_id, best_d = None, math.inf
        for lane_id in parent:
            ex, ey = hd.lanes[lane_id].end
            d = math.hypot(ex - goal_xy[0], ey - goal_xy[1])
            if d < best_d:
                best_id, best_d = lane_id, d
        if best_id is None or best_d > self.cfg.goal_snap_radius_m:
            return None
        return self._unwind(parent, best_id)

    @staticmethod
    def _unwind(parent: dict[str, str | None], last: str) -> list[str]:
        out = [last]
        while (p := parent[out[-1]]) is not None:
            out.append(p)
        return out[::-1]


def route_from_waypoint_file(
    path: Path, geo: GeoReference, start_xy: tuple[float, float] | None, stamp: float = 0.0
) -> Route:
    """Legacy route source: a pre-merged ``lat,lon`` file (e.g. merged_waypoints.txt).

    The route starts ``START_BACKTRACK_M`` behind the waypoint closest to ``start_xy``.
    """
    latlon = read_latlon_file(path)
    xy = remove_consecutive_duplicates(geo.to_map_array(latlon), JUNCTION_MERGE_TOL_M)
    if len(xy) < 2:
        raise RoutingFailure(f"waypoint file {path} has fewer than 2 distinct points")
    if start_xy is not None:
        s = polyline_arc_length(xy)
        i = int(np.argmin(np.hypot(xy[:, 0] - start_xy[0], xy[:, 1] - start_xy[1])))
        i0 = int(np.searchsorted(s, s[i] - START_BACKTRACK_M))
        xy = xy[min(i0, len(xy) - 2) :]
    return Route(
        Header(stamp, FrameId.MAP),
        path.stem,
        (),
        frozen_array(xy),
        warnings=("legacy waypoint-file route: no lane-level information",),
    )
