"""Map consistency checks (run by the map build tool, at startup and in tests)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from rtkad.common.geometry import angle_diff
from rtkad.mapping.model import HDMap


class IssueLevel(Enum):
    ERROR = "error"  # the map must not be used
    WARNING = "warning"  # usable, but a data-quality problem affects driving
    INFO = "info"


@dataclass(frozen=True, slots=True)
class MapIssue:
    level: IssueLevel
    code: str
    element: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level.value.upper()}] {self.code} {self.element}: {self.message}"


@dataclass(frozen=True, slots=True)
class ValidationLimits:
    max_point_gap_m: float = 5.0
    max_junction_gap_m: float = 3.0
    max_node_distance_m: float = 15.0
    min_lane_length_m: float = 1.0
    max_vertex_turn_deg: float = 60.0  # heading jump between consecutive segments


def validate_map(hd_map: HDMap, limits: ValidationLimits | None = None) -> list[MapIssue]:
    lim = limits or ValidationLimits()
    issues: list[MapIssue] = []

    def add(level: IssueLevel, code: str, element: str, message: str) -> None:
        issues.append(MapIssue(level, code, element, message))

    for lane in hd_map.lanes.values():
        if lane.length < lim.min_lane_length_m:
            add(IssueLevel.ERROR, "LANE_TOO_SHORT", lane.id, f"length {lane.length:.2f} m")
        if not np.all(np.isfinite(lane.centerline)):
            add(IssueLevel.ERROR, "NON_FINITE", lane.id, "centreline has NaN/inf")
        seg = np.diff(lane.s)
        if np.any(seg < 1e-6):
            add(IssueLevel.WARNING, "DUPLICATE_POINTS", lane.id, f"{int(np.sum(seg < 1e-6))}")
        big = np.flatnonzero(seg > lim.max_point_gap_m)
        for i in big:
            add(
                IssueLevel.WARNING,
                "POINT_GAP",
                lane.id,
                f"{seg[i]:.1f} m gap at s={lane.s[i]:.1f} m (unrecorded section)",
            )
        turns = np.abs(np.diff(np.unwrap(lane.headings[:-1])))
        n_kinks = int(np.sum(np.degrees(turns) > lim.max_vertex_turn_deg))
        if n_kinks:
            add(
                IssueLevel.WARNING,
                "KINK",
                lane.id,
                f"{n_kinks} heading jump(s) > "
                f"{lim.max_vertex_turn_deg:.0f} deg between consecutive segments",
            )
        for node_id, pt, label in (
            (lane.from_node, lane.start, "start"),
            (lane.to_node, lane.end, "end"),
        ):
            node = hd_map.nodes[node_id]
            d = math.hypot(pt[0] - node.x, pt[1] - node.y)
            if d > lim.max_node_distance_m:
                add(
                    IssueLevel.WARNING,
                    "NODE_FAR",
                    lane.id,
                    f"{label} is {d:.1f} m from node {node_id}",
                )
        succ = hd_map.successors.get(lane.id, ())
        if not succ:
            add(IssueLevel.WARNING, "DEAD_END", lane.id, f"no successor at node {lane.to_node}")
        for s_id in succ:
            nxt = hd_map.lanes[s_id]
            gap = math.hypot(nxt.start[0] - lane.end[0], nxt.start[1] - lane.end[1])
            if gap > lim.max_junction_gap_m:
                add(
                    IssueLevel.WARNING,
                    "JUNCTION_GAP",
                    f"{lane.id}->{s_id}",
                    f"{gap:.1f} m between lane end and successor start",
                )
            turn = math.degrees(abs(angle_diff(nxt.start_heading, lane.end_heading)))
            if turn > 45.0:
                add(IssueLevel.INFO, "TURN", f"{lane.id}->{s_id}", f"{turn:.0f} deg turn")
        if not hd_map.predecessors.get(lane.id):
            add(IssueLevel.INFO, "NO_PREDECESSOR", lane.id, "route can only start on this lane")

    ends = {lane.to_node for lane in hd_map.lanes.values()}
    for key, dest in hd_map.destinations.items():
        if dest.node_id not in ends:
            add(
                IssueLevel.WARNING,
                "DESTINATION_NOT_ON_LANE",
                key,
                f"no lane ends at node {dest.node_id}; routing will snap to a nearby lane end",
            )

    for slot in hd_map.parking_slots.values():
        if slot.access_lane is not None and slot.access_lane not in hd_map.lanes:
            add(IssueLevel.ERROR, "UNKNOWN_LANE", slot.id, f"access lane {slot.access_lane}")
    for sl in hd_map.stop_lines:
        lane = hd_map.lanes[sl.lane_id]
        if not 0.0 <= sl.s <= lane.length:
            add(IssueLevel.ERROR, "STOP_LINE_OFF_LANE", sl.id, f"s={sl.s} outside lane")
    return issues


def has_errors(issues: list[MapIssue]) -> bool:
    return any(i.level is IssueLevel.ERROR for i in issues)
