"""HD map storage: an immutable, lane-level road graph in the ``MAP`` frame.

The map is a directed graph of :class:`Lane` s (driving direction encoded by the vertex
order of the centreline) connected at :class:`MapNode` s (junctions / named places).
Everything is immutable after construction and safe to share between threads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from rtkad.common.frames import GeoReference
from rtkad.common.geometry import (
    PolylineProjection,
    angle_diff,
    interpolate_polyline,
    polyline_arc_length,
    polyline_headings,
    project_to_polyline,
)
from rtkad.msgs.base import frozen_array

HEADING_BASELINE_M = 3.0  # chord length used for lane start/end headings (junction logic) [m]


@dataclass(frozen=True, slots=True)
class MapNode:
    id: str
    x: float  # MAP east [m]
    y: float  # MAP north [m]
    lat_deg: float
    lon_deg: float
    name: str = ""


@dataclass(frozen=True, slots=True)
class Lane:
    """Directed lane with a recorded centreline."""

    id: str
    from_node: str
    to_node: str
    centerline: NDArray[np.float64]  # (N, 2) MAP [m], read-only
    centerline_wgs84: NDArray[np.float64]  # (N, 2) [lat, lon] deg, read-only (source data)
    speed_limit_mps: float
    left_width_m: float  # drivable width left of the centreline [m]
    right_width_m: float  # drivable width right of the centreline [m]
    group: str = ""  # e.g. "THUAN" / "NGHICH" (direction family on the campus loop)
    source: str = ""  # provenance (trace file and index range)
    s: NDArray[np.float64] = field(init=False)  # arc length of each vertex [m]
    headings: NDArray[np.float64] = field(init=False)  # heading of each vertex [rad]

    def __post_init__(self) -> None:
        if self.centerline.ndim != 2 or self.centerline.shape[1] != 2:
            raise ValueError(f"lane {self.id}: centerline must be (N, 2)")
        if len(self.centerline) < 2:
            raise ValueError(f"lane {self.id}: needs at least 2 points")
        object.__setattr__(self, "s", frozen_array(polyline_arc_length(self.centerline)))
        object.__setattr__(self, "headings", frozen_array(polyline_headings(self.centerline)))

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def start(self) -> tuple[float, float]:
        return float(self.centerline[0, 0]), float(self.centerline[0, 1])

    @property
    def end(self) -> tuple[float, float]:
        return float(self.centerline[-1, 0]), float(self.centerline[-1, 1])

    def heading_between(self, s0: float, s1: float) -> float:
        """Direction [rad] of the chord from arc length ``s0`` to ``s1`` (robust to jitter)."""
        x0, y0 = self.point_at(s0)
        x1, y1 = self.point_at(s1)
        if math.hypot(x1 - x0, y1 - y0) < 1e-9:
            return self.heading_at(s0)
        return math.atan2(y1 - y0, x1 - x0)

    @property
    def start_heading(self) -> float:
        """Heading at the lane start, averaged over :data:`HEADING_BASELINE_M`."""
        return self.heading_between(0.0, min(HEADING_BASELINE_M, self.length))

    @property
    def end_heading(self) -> float:
        """Heading at the lane end, averaged over :data:`HEADING_BASELINE_M`."""
        return self.heading_between(max(0.0, self.length - HEADING_BASELINE_M), self.length)

    def point_at(self, s: float) -> tuple[float, float]:
        return interpolate_polyline(self.centerline, self.s, s)

    def heading_at(self, s: float) -> float:
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2))
        return float(self.headings[i])

    def project(
        self, x: float, y: float, s_hint: float | None = None, window: float | None = None
    ) -> PolylineProjection:
        return project_to_polyline(self.centerline, self.s, (x, y), s_hint=s_hint, window=window)

    def slice(self, s_start: float, s_end: float) -> NDArray[np.float64]:
        """Centreline between two arc lengths (interpolated end points)."""
        s0 = max(0.0, min(s_start, self.length))
        s1 = max(s0, min(s_end, self.length))
        inner = (self.s > s0) & (self.s < s1)
        pts = [self.point_at(s0), *map(tuple, self.centerline[inner]), self.point_at(s1)]
        return np.asarray(pts, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ParkingSlot:
    id: str
    polygon: NDArray[np.float64]  # (4, 2) MAP corners [m]
    heading: float  # parking direction [rad]
    access_lane: str | None = None


@dataclass(frozen=True, slots=True)
class StopLine:
    id: str
    lane_id: str
    s: float  # position on the lane [m]


@dataclass(frozen=True, slots=True)
class PointOfInterest:
    id: str
    name: str
    x: float  # MAP [m]
    y: float  # MAP [m]
    radius_m: float
    audio_file: str | None = None

    def contains(self, x: float, y: float) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius_m


@dataclass(frozen=True, slots=True)
class Destination:
    key: str  # operator-facing key, e.g. "khu_d"
    node_id: str
    display_name: str


@dataclass(frozen=True)
class HDMap:
    name: str
    geo: GeoReference
    nodes: dict[str, MapNode]
    lanes: dict[str, Lane]
    successors: dict[str, tuple[str, ...]]
    predecessors: dict[str, tuple[str, ...]]
    destinations: dict[str, Destination]
    pois: tuple[PointOfInterest, ...] = ()
    parking_slots: dict[str, ParkingSlot] = field(default_factory=dict)
    stop_lines: tuple[StopLine, ...] = ()
    junction_max_heading_change_deg: float = 100.0


def compute_topology(
    lanes: dict[str, Lane],
    max_heading_change_deg: float,
    overrides: dict[str, tuple[str, ...]] | None = None,
    max_gap_m: float = math.inf,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Derive lane successors from shared nodes + geometric continuity.

    A lane ``b`` succeeds ``a`` when ``b.from_node == a.to_node``, the heading change
    between the end of ``a`` and the start of ``b`` is below ``max_heading_change_deg``
    (this excludes U-turns onto the opposite-direction lane) and the gap between the end of
    ``a`` and the start of ``b`` is at most ``max_gap_m`` (no connection through unrecorded
    road). ``overrides`` replaces the computed successors of the listed lanes.
    """
    limit = math.radians(max_heading_change_deg)
    succ: dict[str, tuple[str, ...]] = {}
    for a in lanes.values():
        cands = [
            b.id
            for b in lanes.values()
            if b.id != a.id
            and b.from_node == a.to_node
            and abs(angle_diff(b.start_heading, a.end_heading)) <= limit
            and math.hypot(b.start[0] - a.end[0], b.start[1] - a.end[1]) <= max_gap_m
        ]
        succ[a.id] = tuple(sorted(cands))
    if overrides:
        for lane_id, targets in overrides.items():
            succ[lane_id] = tuple(targets)
    pred: dict[str, list[str]] = {lane_id: [] for lane_id in lanes}
    for src_id, targets in succ.items():
        for dst_id in targets:
            pred[dst_id].append(src_id)
    return succ, {k: tuple(sorted(v)) for k, v in pred.items()}
