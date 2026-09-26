"""Map file format (YAML manifest + one lat/lon CSV per lane centreline).

``map.yaml``::

    format_version: 1
    name: hcmute_campus
    origin: {lat_deg: 10.85325, lon_deg: 106.77151}
    junction_max_heading_change_deg: 100
    junction_max_gap_m: 15           # lanes further apart are not connected
    lane_defaults: {speed_limit_mps: 2.8, left_width_m: 4.02, right_width_m: 1.98}
    nodes:
      A: {lat_deg: ..., lon_deg: ..., name: Khu C}
    lanes:
      - {id: T_A_BB, from: A, to: BB, group: THUAN, centerline: lanes/T_A_BB.csv, source: ...}
    successor_overrides: {}          # optional: lane id -> [successor lane ids]
    destinations:
      khu_d: {node: BB, display_name: Khu D}
    pois:
      - {id: khu_c, name: Khu C, lat_deg: ..., lon_deg: ..., radius_m: 50, audio: ...}
    parking_slots: []                # {id, corners: [[lat, lon] x4], heading_deg, access_lane}
    stop_lines: []                   # {id, lane, s_m}

Lane CSV files contain one ``lat,lon`` pair (degrees) per line, i.e. exactly the format of
the recorded legacy traces, so existing tooling keeps working.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from rtkad.common.errors import MapError
from rtkad.common.frames import GeoReference, heading_deg_to_yaw
from rtkad.mapping.model import (
    Destination,
    HDMap,
    Lane,
    MapNode,
    ParkingSlot,
    PointOfInterest,
    StopLine,
    compute_topology,
)
from rtkad.msgs.base import frozen_array

FORMAT_VERSION = 1


def read_latlon_file(path: Path) -> NDArray[np.float64]:
    """Read a ``lat,lon`` text file (blank lines ignored). Raises MapError on bad lines."""
    rows: list[tuple[float, float]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MapError(f"cannot read {path}: {exc}") from exc
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) != 2:
            raise MapError(f"{path}:{lineno}: expected 'lat,lon', got {line!r}")
        try:
            lat, lon = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise MapError(f"{path}:{lineno}: {exc}") from exc
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise MapError(f"{path}:{lineno}: non-finite coordinate")
        rows.append((lat, lon))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 2)


def write_latlon_file(path: Path, latlon: NDArray[np.float64]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{lat:.10f},{lon:.10f}" for lat, lon in latlon]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _req(data: dict[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise MapError(f"{where}: missing key '{key}'")
    return data[key]


def load_map(path: str | Path) -> HDMap:
    """Parse and build an :class:`HDMap` (topology is derived, see ``compute_topology``)."""
    map_path = Path(path)
    try:
        raw = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise MapError(f"cannot load map {map_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise MapError(f"{map_path}: top level must be a mapping")
    version = raw.get("format_version")
    if version != FORMAT_VERSION:
        raise MapError(f"{map_path}: unsupported format_version {version}")
    root = map_path.parent
    origin = _req(raw, "origin", str(map_path))
    geo = GeoReference(float(origin["lat_deg"]), float(origin["lon_deg"]))
    defaults = raw.get("lane_defaults", {})

    nodes: dict[str, MapNode] = {}
    for node_id, nd in (raw.get("nodes") or {}).items():
        lat, lon = float(_req(nd, "lat_deg", node_id)), float(_req(nd, "lon_deg", node_id))
        x, y = geo.to_map(lat, lon)
        nodes[str(node_id)] = MapNode(str(node_id), x, y, lat, lon, str(nd.get("name", "")))

    lanes: dict[str, Lane] = {}
    for ld in raw.get("lanes") or []:
        lane_id = str(_req(ld, "id", "lane"))
        if lane_id in lanes:
            raise MapError(f"duplicate lane id {lane_id}")
        from_node, to_node = str(_req(ld, "from", lane_id)), str(_req(ld, "to", lane_id))
        for node in (from_node, to_node):
            if node not in nodes:
                raise MapError(f"lane {lane_id} references unknown node {node}")
        latlon = read_latlon_file(root / str(_req(ld, "centerline", lane_id)))
        if len(latlon) < 2:
            raise MapError(f"lane {lane_id}: centreline has fewer than 2 points")

        def pick(key: str, lane: dict[str, Any] = ld, where: str = lane_id) -> float:
            if key in lane:
                return float(lane[key])
            return float(_req(defaults, key, f"lane {where} / lane_defaults"))

        lanes[lane_id] = Lane(
            id=lane_id,
            from_node=from_node,
            to_node=to_node,
            centerline=frozen_array(geo.to_map_array(latlon)),
            centerline_wgs84=frozen_array(latlon),
            speed_limit_mps=pick("speed_limit_mps"),
            left_width_m=pick("left_width_m"),
            right_width_m=pick("right_width_m"),
            group=str(ld.get("group", "")),
            source=str(ld.get("source", "")),
        )

    max_turn = float(raw.get("junction_max_heading_change_deg", 100.0))
    overrides_raw = raw.get("successor_overrides") or {}
    overrides = {str(k): tuple(str(v) for v in vs) for k, vs in overrides_raw.items()}
    for lane_id, targets in overrides.items():
        for t in (lane_id, *targets):
            if t not in lanes:
                raise MapError(f"successor_overrides references unknown lane {t}")
    max_gap = float(raw.get("junction_max_gap_m", math.inf))
    succ, pred = compute_topology(lanes, max_turn, overrides, max_gap)

    destinations: dict[str, Destination] = {}
    for key, dd in (raw.get("destinations") or {}).items():
        node = str(_req(dd, "node", f"destination {key}"))
        if node not in nodes:
            raise MapError(f"destination {key} references unknown node {node}")
        destinations[str(key)] = Destination(str(key), node, str(dd.get("display_name", key)))

    pois = []
    for pd in raw.get("pois") or []:
        x, y = geo.to_map(float(pd["lat_deg"]), float(pd["lon_deg"]))
        pois.append(
            PointOfInterest(
                str(pd["id"]),
                str(pd.get("name", pd["id"])),
                x,
                y,
                float(pd["radius_m"]),
                pd.get("audio"),
            )
        )

    slots: dict[str, ParkingSlot] = {}
    for sd in raw.get("parking_slots") or []:
        corners = geo.to_map_array(np.asarray(sd["corners"], dtype=np.float64))
        if corners.shape != (4, 2):
            raise MapError(f"parking slot {sd.get('id')}: needs 4 corners")
        slots[str(sd["id"])] = ParkingSlot(
            str(sd["id"]),
            frozen_array(corners),
            heading_deg_to_yaw(float(sd.get("heading_deg", 0.0))),
            sd.get("access_lane"),
        )

    stop_lines = []
    for st in raw.get("stop_lines") or []:
        lane_id = str(st["lane"])
        if lane_id not in lanes:
            raise MapError(f"stop line {st.get('id')} references unknown lane {lane_id}")
        stop_lines.append(StopLine(str(st["id"]), lane_id, float(st["s_m"])))

    return HDMap(
        name=str(raw.get("name", map_path.stem)),
        geo=geo,
        nodes=nodes,
        lanes=lanes,
        successors=succ,
        predecessors=pred,
        destinations=destinations,
        pois=tuple(pois),
        parking_slots=slots,
        stop_lines=tuple(stop_lines),
        junction_max_heading_change_deg=max_turn,
    )
