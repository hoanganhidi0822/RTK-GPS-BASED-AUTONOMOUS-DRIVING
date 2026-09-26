from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rtkad.common.errors import MapError, MapQueryFailure, RoutingFailure
from rtkad.common.frames import GeoReference
from rtkad.mapping.builder import build_map
from rtkad.mapping.io import load_map, read_latlon_file, write_latlon_file
from rtkad.mapping.query import MapQuery
from rtkad.mapping.validation import IssueLevel, validate_map
from rtkad.routing.router import LaneGraphRouter, RouterConfig, route_from_waypoint_file

REPO = Path(__file__).resolve().parents[2]
CAMPUS = REPO / "data/maps/hcmute_campus"


@pytest.fixture(scope="module")
def campus() -> MapQuery:
    return MapQuery(load_map(CAMPUS / "map.yaml"))


def test_campus_map_loads_and_validates(campus: MapQuery) -> None:
    hd = campus.map
    assert len(hd.lanes) == 24
    assert set(hd.destinations) == {
        "khu_c",
        "khu_d",
        "trung_tam",
        "trung_tam_truoc",
        "viet_duc",
        "go",
    }
    issues = validate_map(hd)
    assert not [i for i in issues if i.level is IssueLevel.ERROR]
    # the NGHICH loop is closed, the THUAN loop is broken at K->A (never recorded)
    assert hd.successors["N_BB_A"] == ("N_A_K",)
    assert hd.successors["T_K_A"] == ()


def test_campus_map_is_reproducible(tmp_path: Path) -> None:
    """Rebuilding from the spec yields exactly the committed lane files."""
    result = build_map(CAMPUS / "build_spec.yaml", tmp_path)
    assert result.map_file.exists()
    for lane_file in (CAMPUS / "lanes").glob("*.csv"):
        assert (tmp_path / "lanes" / lane_file.name).read_text() == lane_file.read_text()


def test_lane_geometry_is_clean(campus: MapQuery) -> None:
    for lane in campus.map.lanes.values():
        seg = np.diff(lane.s)
        assert seg.min() >= 0.29, lane.id  # standstill jitter removed (0.3 m decimation)
        # no backward jumps where two recordings were joined
        turns = np.degrees(np.abs(np.diff(np.unwrap(lane.headings[:-1]))))
        assert turns.max() < 90.0, lane.id


def test_nearest_lane_respects_direction(campus: MapQuery) -> None:
    lane = campus.map.lanes["T_A_BB"]
    x, y = lane.point_at(40.0)
    yaw = lane.heading_at(40.0)
    assert campus.get_nearest_lane(x, y, yaw).lane.id == "T_A_BB"
    opposite = campus.get_nearest_lane(x, y, yaw + math.pi)
    assert opposite.lane.id == "N_BB_A"
    assert opposite.distance > 1.0  # the opposite lane is the other side of the road
    with pytest.raises(MapQueryFailure, match="no lane within"):
        campus.get_nearest_lane(x + 500.0, y, yaw)


def test_query_api(campus: MapQuery) -> None:
    assert [ln.id for ln in campus.get_successor_lanes("T_BB_B")] == ["N_B_J", "T_B_TT"]
    assert [ln.id for ln in campus.get_predecessor_lanes("T_TT_C")] == ["T_B_TT", "T_J_TT"]
    assert campus.get_speed_limit("T_A_BB") == pytest.approx(2.8)
    assert campus.get_parking_slots() == ()
    lane = campus.map.lanes["N_K_I"]
    proj = campus.project_to_lane("N_K_I", *lane.point_at(10.0))
    assert proj.s == pytest.approx(10.0, abs=1e-6)
    pois = campus.get_pois_at(*campus.map.lanes["T_A_BB"].point_at(0.0))
    assert "khu_c" in [p.id for p in pois]
    with pytest.raises(MapQueryFailure):
        campus.get_destination("maker_space")


def _router(campus: MapQuery) -> LaneGraphRouter:
    return LaneGraphRouter(campus, RouterConfig())


def _start_on(campus: MapQuery, lane_id: str, s: float) -> tuple[float, float, float]:
    lane = campus.map.lanes[lane_id]
    x, y = lane.point_at(s)
    return x, y, lane.heading_at(s)


def test_route_along_thuan_direction(campus: MapQuery) -> None:
    route = _router(campus).plan(*_start_on(campus, "T_A_BB", 20.0), "go")
    assert [s.lane_id for s in route.segments] == [
        "T_A_BB",
        "T_BB_B",
        "T_B_TT",
        "T_TT_C",
        "T_C_CC",
        "T_CC_F",
        "T_F_G",
    ]
    assert route.segments[0].s_start == pytest.approx(18.0)
    assert not route.approximate_goal
    gaps = np.hypot(*np.diff(route.points, axis=0).T)
    assert gaps.max() < 7.0
    goal = campus.map.lanes["T_F_G"].end
    assert route.goal_xy == pytest.approx(goal)


def test_route_opposite_direction_uses_other_loop(campus: MapQuery) -> None:
    route = _router(campus).plan(*_start_on(campus, "N_BB_A", 30.0), "khu_d")
    ids = [s.lane_id for s in route.segments]
    assert ids[0] == "N_BB_A"
    assert ids[-1] == "N_B_BB"
    assert all(i.startswith("N_") for i in ids)


def test_route_on_same_lane(campus: MapQuery) -> None:
    route = _router(campus).plan(*_start_on(campus, "T_A_BB", 10.0), "khu_d")
    assert [s.lane_id for s in route.segments] == ["T_A_BB"]


def test_route_failures(campus: MapQuery) -> None:
    router = _router(campus)
    with pytest.raises(RoutingFailure, match="unknown destination"):
        router.plan(*_start_on(campus, "T_A_BB", 10.0), "moon")
    with pytest.raises(RoutingFailure, match="no lane within"):
        router.plan(1e4, 1e4, 0.0, "go")
    # J spur is a dead end: nothing is reachable from its end except the goal J itself
    with pytest.raises(RoutingFailure, match="not reachable"):
        router.plan(*_start_on(campus, "N_B_J", 60.0), "go")


def _write_spec(tmp: Path, traces: dict[str, np.ndarray], lanes: str) -> Path:
    geo = GeoReference(10.85, 106.77)
    for name, xy in traces.items():
        latlon = np.array([geo.to_wgs84(x, y) for x, y in xy])
        write_latlon_file(tmp / "traces" / name, latlon)
    n1 = geo.to_wgs84(0.0, 0.0)
    n2 = geo.to_wgs84(50.0, 0.0)
    n3 = geo.to_wgs84(100.0, 0.0)
    spec = f"""
name: synthetic
origin: {{lat_deg: 10.85, lon_deg: 106.77}}
trace_root: traces
min_point_spacing_m: 0.3
join_blend_m: 2.0
junction_max_gap_m: 15.0
lane_defaults: {{speed_limit_mps: 3.0, left_width_m: 3.0, right_width_m: 1.0}}
nodes:
  P: {{lat_deg: {n1[0]}, lon_deg: {n1[1]}}}
  Q: {{lat_deg: {n2[0]}, lon_deg: {n2[1]}}}
  R: {{lat_deg: {n3[0]}, lon_deg: {n3[1]}}}
destinations:
  far: {{node: R, display_name: Far}}
{lanes}
"""
    path = tmp / "spec.yaml"
    path.write_text(spec)
    return path


def test_builder_trims_overlap_and_jitter(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    first = np.column_stack((np.linspace(0, 60, 61), np.zeros(61)))
    jitter = rng.normal(0.0, 0.004, (6, 2))  # standstill at the start of the recording
    first = np.vstack((jitter, first))
    second = np.column_stack((np.linspace(48, 100, 53), np.full(53, 0.8)))  # overlaps 12 m
    spec = _write_spec(
        tmp_path,
        {"a.txt": first, "b.txt": second},
        """lanes:
  - {id: L1, from: P, to: Q, parts: [{trace: a.txt, end: Q}]}
  - id: L2
    from: Q
    to: R
    parts: [{trace: a.txt, start: Q}, {trace: b.txt}]
""",
    )
    result = build_map(spec, tmp_path / "out")
    hd = load_map(result.map_file)
    l1, l2 = hd.lanes["L1"], hd.lanes["L2"]
    assert l1.end == pytest.approx(l2.start)  # shared split vertex
    assert np.all(np.diff(l2.centerline[:, 0]) > 0.0)  # no backward jump at the join
    assert np.diff(l1.s).min() >= 0.3 - 1e-9
    assert result.lanes[1].part_gaps_m[0] == pytest.approx(2.0, abs=0.9)
    assert hd.successors["L1"] == ("L2",)
    route = LaneGraphRouter(MapQuery(hd)).plan(1.0, 0.0, 0.0, "far")
    assert [s.lane_id for s in route.segments] == ["L1", "L2"]


def test_router_snaps_to_nearest_reachable_end(tmp_path: Path) -> None:
    trace = np.column_stack((np.linspace(0, 80, 81), np.zeros(81)))
    spec = _write_spec(
        tmp_path,
        {"a.txt": trace},
        """lanes:
  - {id: L1, from: P, to: Q, parts: [{trace: a.txt}]}
""",
    )
    hd = load_map(build_map(spec, tmp_path / "out").map_file)
    router = LaneGraphRouter(MapQuery(hd), RouterConfig(goal_snap_radius_m=30.0))
    route = router.plan(1.0, 0.0, 0.0, "far")  # R is 20 m past the end of L1
    assert route.approximate_goal
    assert "approximate goal" in route.warnings[0]
    tight = LaneGraphRouter(MapQuery(hd), RouterConfig(goal_snap_radius_m=10.0))
    with pytest.raises(RoutingFailure):
        tight.plan(1.0, 0.0, 0.0, "far")


def test_parser_errors(tmp_path: Path) -> None:
    (tmp_path / "map.yaml").write_text("format_version: 99\n")
    with pytest.raises(MapError, match="format_version"):
        load_map(tmp_path / "map.yaml")
    (tmp_path / "bad.csv").write_text("10.0,106.0\nnot,a,number\n")
    with pytest.raises(MapError, match=r"bad\.csv:2"):
        read_latlon_file(tmp_path / "bad.csv")


def test_legacy_waypoint_file_route() -> None:
    geo = GeoReference(10.8532570333, 106.7715131967)
    route = route_from_waypoint_file(REPO / "Assistance_Astar/merged_waypoints.txt", geo, None)
    assert len(route.points) > 100
    assert route.segments == ()
    start = tuple(route.points[50])
    cropped = route_from_waypoint_file(
        REPO / "Assistance_Astar/merged_waypoints.txt", geo, (start[0], start[1])
    )
    assert len(cropped.points) < len(route.points)
