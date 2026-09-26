"""Map generation pipeline: recorded GNSS traces -> lane-level HD map.

The prototype routed over 15 named checkpoints and four hand-written dictionaries that
mapped graph edges to *whole* recorded trace files. Several traces span multiple edges, some
edges pointed to empty files and two edges pointed to the same file. This builder turns the
same recordings into a consistent lane graph, reproducibly, from a declarative spec:

.. code-block:: yaml

    name: hcmute_campus
    origin: {lat_deg: ..., lon_deg: ...}
    trace_root: ../../../Assistance_Astar/MAP_NT      # relative to the spec file
    max_split_distance_m: 15.0    # node must be this close to the trace to split there
    max_part_gap_m: 15.0          # parts joined across a larger gap are rejected
    min_point_spacing_m: 0.3      # decimation of standstill jitter
    join_blend_m: 4.0             # next part starts at least this far from the previous end
    nodes: {A: {lat_deg: ..., lon_deg: ..., name: Khu C}, ...}
    lanes:
      - id: T_F_G
        from: F
        to: G
        group: THUAN
        parts:                                     # concatenated in order
          - {trace: THUAN/waypoints_6.txt, start: F}          # from node F to the end
          - {trace: THUAN/waypoints_7.txt, end: G}            # from the start to node G
    # copied verbatim into map.yaml:
    lane_defaults: {...}
    junction_max_heading_change_deg: 100
    destinations: {...}
    pois: [...]

A part without ``start``/``end`` uses the beginning/end of the trace; a node name splits the
trace at its closest vertex (searching forward from the part start), so two lanes split at
the same node share that vertex exactly (zero junction gap).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from rtkad.common.errors import MapError
from rtkad.common.frames import GeoReference
from rtkad.mapping.io import FORMAT_VERSION, load_map, read_latlon_file, write_latlon_file
from rtkad.mapping.validation import IssueLevel, MapIssue, validate_map

PASSTHROUGH_KEYS = (
    "lane_defaults",
    "junction_max_heading_change_deg",
    "junction_max_gap_m",
    "destinations",
    "pois",
    "parking_slots",
    "stop_lines",
    "successor_overrides",
)


@dataclass
class BuiltLane:
    id: str
    latlon: NDArray[np.float64]
    source: str
    part_gaps_m: list[float] = field(default_factory=list)


@dataclass
class BuildResult:
    map_file: Path
    lanes: list[BuiltLane]
    issues: list[MapIssue]
    excluded_traces: list[str]


def _dedupe(latlon: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(latlon) == 0:
        return latlon
    keep = np.ones(len(latlon), dtype=bool)
    keep[1:] = np.any(np.diff(latlon, axis=0) != 0.0, axis=1)
    out: NDArray[np.float64] = latlon[keep]
    return out


def _decimate(xy: NDArray[np.float64], min_spacing: float) -> NDArray[np.intp]:
    """Indices of vertices kept so that consecutive vertices are >= ``min_spacing`` apart.

    Removes GNSS jitter recorded while the vehicle was standing still (mm-scale segments
    with random headings). The first and last vertices are always kept.
    """
    keep = [0]
    for i in range(1, len(xy) - 1):
        if math.hypot(*(xy[i] - xy[keep[-1]])) >= min_spacing:
            keep.append(i)
    last = len(xy) - 1
    if last > 0:
        if len(keep) > 1 and math.hypot(*(xy[last] - xy[keep[-1]])) < min_spacing:
            keep[-1] = last
        else:
            keep.append(last)
    return np.asarray(keep, dtype=np.intp)


def _first_index_ahead(xy: NDArray[np.float64], anchor: tuple[float, float], heading: float) -> int:
    """First vertex of ``xy`` lying ahead of ``anchor`` along ``heading``.

    Consecutive recordings often overlap (the next trace starts *behind* the end of the
    previous one); concatenating them naively makes the reference line jump backwards.
    """
    ahead = (xy[:, 0] - anchor[0]) * math.cos(heading) + (xy[:, 1] - anchor[1]) * math.sin(heading)
    idx = np.flatnonzero(ahead > 0.0)
    return int(idx[0]) if len(idx) else len(xy)


def _chord_heading(xy: NDArray[np.float64], baseline: float) -> float:
    """Heading of the last ``baseline`` metres of a polyline."""
    end = xy[-1]
    d = np.hypot(xy[:, 0] - end[0], xy[:, 1] - end[1])
    far = np.flatnonzero(d >= baseline)
    start = xy[far[-1]] if len(far) else xy[0]
    return math.atan2(end[1] - start[1], end[0] - start[0])


def _split_index(
    xy: NDArray[np.float64], node_xy: tuple[float, float], lo: int, max_dist: float, where: str
) -> int:
    d = np.hypot(xy[lo:, 0] - node_xy[0], xy[lo:, 1] - node_xy[1])
    i = int(np.argmin(d))
    if d[i] > max_dist:
        raise MapError(f"{where}: trace passes {d[i]:.1f} m from the split node (> {max_dist})")
    return lo + i


def build_map(spec_path: str | Path, out_dir: str | Path) -> BuildResult:
    spec_file = Path(spec_path)
    spec: dict[str, Any] = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
    out = Path(out_dir)
    geo = GeoReference(float(spec["origin"]["lat_deg"]), float(spec["origin"]["lon_deg"]))
    trace_root = (spec_file.parent / spec["trace_root"]).resolve()
    max_split = float(spec.get("max_split_distance_m", 15.0))
    max_gap = float(spec.get("max_part_gap_m", 15.0))
    min_spacing = float(spec.get("min_point_spacing_m", 0.3))
    join_blend = float(spec.get("join_blend_m", 0.0))
    nodes = {str(k): v for k, v in spec["nodes"].items()}
    node_xy = {k: geo.to_map(float(v["lat_deg"]), float(v["lon_deg"])) for k, v in nodes.items()}

    cache: dict[str, NDArray[np.float64]] = {}

    def trace(name: str) -> NDArray[np.float64]:
        if name not in cache:
            data = _dedupe(read_latlon_file(trace_root / name))
            if len(data) < 2:
                raise MapError(f"trace {name} is empty or has a single point")
            cache[name] = data
        return cache[name]

    built: list[BuiltLane] = []
    for lane in spec["lanes"]:
        lane_id = str(lane["id"])
        pieces: list[NDArray[np.float64]] = []
        sources: list[str] = []
        gaps: list[float] = []
        for part in lane["parts"]:
            name = str(part["trace"])
            latlon = trace(name)
            xy = geo.to_map_array(latlon)
            where = f"lane {lane_id} part {name}"
            i0 = 0
            if part.get("start") is not None:
                i0 = _split_index(xy, node_xy[str(part["start"])], 0, max_split, where)
            i1 = len(xy) - 1
            if part.get("end") is not None:
                i1 = _split_index(xy, node_xy[str(part["end"])], i0, max_split, where)
            if i1 - i0 < 1:
                raise MapError(f"{where}: empty slice [{i0}:{i1 + 1}]")
            if pieces:
                acc = geo.to_map_array(np.vstack(pieces))
                anchor = (float(acc[-1, 0]), float(acc[-1, 1]))
                skip = _first_index_ahead(xy[i0 : i1 + 1], anchor, _chord_heading(acc, 5.0))
                i0 += skip
                # Two recordings of the same road are typically ~1 m apart laterally: skip
                # the first metres of the next part so the transition is spread out.
                while (
                    i0 < i1
                    and math.hypot(xy[i0, 0] - anchor[0], xy[i0, 1] - anchor[1]) < join_blend
                ):
                    i0 += 1
                if i1 - i0 < 1:
                    raise MapError(f"{where}: nothing left after removing the overlap")
                gap = math.hypot(xy[i0, 0] - anchor[0], xy[i0, 1] - anchor[1])
                if gap > max_gap:
                    raise MapError(f"{where}: {gap:.1f} m gap to the previous part (> {max_gap})")
                gaps.append(gap)
            pieces.append(latlon[i0 : i1 + 1])
            sources.append(f"{name}[{i0}:{i1 + 1}]")
        merged = np.vstack(pieces)
        kept = merged[_decimate(geo.to_map_array(merged), min_spacing)]
        built.append(BuiltLane(lane_id, kept, " + ".join(sources), gaps))

    lanes_dir = out / "lanes"
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "name": spec["name"],
        "origin": spec["origin"],
        "generated_from": str(spec_file.name),
        "nodes": nodes,
        "lanes": [],
    }
    for key in PASSTHROUGH_KEYS:
        if key in spec:
            manifest[key] = spec[key]
    spec_lanes = {str(ln["id"]): ln for ln in spec["lanes"]}
    for bl in built:
        ln = spec_lanes[bl.id]
        write_latlon_file(lanes_dir / f"{bl.id}.csv", bl.latlon)
        entry: dict[str, Any] = {
            "id": bl.id,
            "from": ln["from"],
            "to": ln["to"],
            "group": ln.get("group", ""),
            "centerline": f"lanes/{bl.id}.csv",
            "source": bl.source,
        }
        for key in ("speed_limit_mps", "left_width_m", "right_width_m"):
            if key in ln:
                entry[key] = ln[key]
        manifest["lanes"].append(entry)
    out.mkdir(parents=True, exist_ok=True)
    map_file = out / "map.yaml"
    header = (
        "# GENERATED by tools/build_map.py from "
        f"{spec_file.name} - do not edit by hand; edit the spec and rebuild.\n"
    )
    map_file.write_text(
        header + yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    used = {str(p["trace"]) for ln in spec["lanes"] for p in ln["parts"]}
    excluded = sorted(
        str(p.relative_to(trace_root))
        for p in trace_root.rglob("*.txt")
        if str(p.relative_to(trace_root)) not in used
    )
    issues = validate_map(load_map(map_file))
    return BuildResult(map_file, built, issues, excluded)


def render_report(result: BuildResult) -> str:
    """Markdown build/validation report stored next to the generated map."""
    lines = [
        f"# Map build report: `{result.map_file.parent.name}`",
        "",
        "Generated by `tools/build_map.py`. Re-run the tool after editing `build_spec.yaml`.",
        "",
        "## Lanes",
        "",
        "| lane | points | source | part gaps [m] |",
        "|---|---|---|---|",
    ]
    for bl in result.lanes:
        gaps = ", ".join(f"{g:.1f}" for g in bl.part_gaps_m) or "-"
        lines.append(f"| `{bl.id}` | {len(bl.latlon)} | `{bl.source}` | {gaps} |")
    lines += ["", "## Validation", ""]
    for level in (IssueLevel.ERROR, IssueLevel.WARNING, IssueLevel.INFO):
        items = [i for i in result.issues if i.level is level]
        lines.append(f"### {level.value.capitalize()} ({len(items)})")
        lines.append("")
        lines += [f"- `{i.code}` **{i.element}**: {i.message}" for i in items] or ["- none"]
        lines.append("")
    lines += ["## Traces not used", ""]
    lines += [f"- `{t}`" for t in result.excluded_traces] or ["- none"]
    lines.append("")
    return "\n".join(lines)
