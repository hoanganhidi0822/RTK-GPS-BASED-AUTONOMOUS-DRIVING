"""Engineering debug viewer (matplotlib).

Layout: bird's-eye map (HD map lanes and road edges, route, sampled candidates, selected
trajectory, ego footprint with steering, lookahead point, perception objects, planner
obstacles with their collision radius, pedestrian/hazard zones, POIs, driven trail) +
a status panel (system / localization / planner / decision / controller / perception /
faults / runtime metrics) + time series (speed, steering, cross-track error, speed level)
+ operator buttons that emit Commands (the viewer never changes the state directly).

Artists are created once and only their data is updated every frame. The viewer consumes
:class:`~rtkad.visualization.snapshot.DebugSnapshot` s only; ``render_snapshot`` produces a
PNG headlessly (docs, CI).
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from rtkad.common.geometry import SE2
from rtkad.config.schema import StackConfig
from rtkad.mapping.model import HDMap
from rtkad.msgs.system import CommandType
from rtkad.visualization.snapshot import DebugSnapshot, collect_snapshot

if TYPE_CHECKING:
    from rtkad.app.stack import Stack

CLASS_COLORS = {
    "pedestrian": "#d62728",
    "cyclist": "#ff7f0e",
    "vehicle": "#9467bd",
    "unknown": "#7f7f7f",
}
STATE_COLORS = {
    "TRACKING": "#2ca02c",
    "DEGRADED": "#ff7f0e",
    "SAFETY_STOP": "#d62728",
    "REPLANNING": "#d62728",
    "EMERGENCY_STOP": "#8b0000",
    "FAILED": "#8b0000",
    "PAUSED": "#1f77b4",
    "COMPLETED": "#1f77b4",
}


def _fmt(v: float, spec: str = "+.2f", unit: str = "") -> str:
    return "--" if v is None or not math.isfinite(v) else f"{v:{spec}}{unit}"


class DebugViewer:
    def __init__(self, fig: Any, cfg: StackConfig, hd_map: HDMap | None) -> None:
        from matplotlib.collections import LineCollection
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Circle, Polygon

        self.fig = fig
        self.cfg = cfg
        self.vis = cfg.visualization
        self.hd_map = hd_map
        gs = GridSpec(
            4,
            3,
            figure=fig,
            width_ratios=[2.3, 1, 1],
            left=0.03,
            right=0.99,
            top=0.97,
            bottom=0.1,
            wspace=0.25,
            hspace=0.45,
        )
        self.ax = fig.add_subplot(gs[:, 0])
        self.ax_text = fig.add_subplot(gs[0:2, 1:])
        self.ax_speed = fig.add_subplot(gs[2, 1])
        self.ax_steer = fig.add_subplot(gs[2, 2])
        self.ax_cte = fig.add_subplot(gs[3, 1])
        self.ax_level = fig.add_subplot(gs[3, 2])
        ax = self.ax
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#fafafa")
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        self._rotated: list[Any] = []

        # static layer: HD map
        if hd_map is not None:
            centre, edges = [], []
            for lane in hd_map.lanes.values():
                c = lane.centerline
                centre.append(c)
                h = lane.headings
                n = np.column_stack((-np.sin(h), np.cos(h)))
                edges.append(c + n * lane.left_width_m)
                edges.append(c - n * lane.right_width_m)
            lc = LineCollection(centre, colors="#bdbdbd", linewidths=1.0, zorder=1)
            le = LineCollection(edges, colors="#dddddd", linewidths=0.6, linestyles="--", zorder=0)
            ax.add_collection(le)
            ax.add_collection(lc)
            self._rotated += [lc, le]
            for poi in hd_map.pois:
                circ = ax.add_patch(
                    Circle((poi.x, poi.y), poi.radius_m, fill=False, ec="#9ecae1", lw=0.6, zorder=0)
                )
                txt = ax.text(poi.x, poi.y, poi.name, fontsize=7, color="#6baed6", ha="center")
                self._rotated += [circ, txt]
            allpts = np.vstack(centre) if centre else np.zeros((1, 2))
            ax.set_xlim(allpts[:, 0].min() - 10, allpts[:, 0].max() + 10)
            ax.set_ylim(allpts[:, 1].min() - 10, allpts[:, 1].max() + 10)

        # dynamic layer
        (self.route_line,) = ax.plot(
            [], [], color="#1f77b4", lw=1.2, alpha=0.6, zorder=2, label="route"
        )
        self.cand = LineCollection([], colors="#2ca02c", linewidths=0.5, alpha=0.25, zorder=3)
        ax.add_collection(self.cand)
        (self.traj_line,) = ax.plot(
            [], [], color="#00bcd4", lw=3.0, alpha=0.9, zorder=4, label="trajectory"
        )
        (self.trail,) = ax.plot([], [], color="#555555", lw=0.8, ls=":", zorder=3, label="driven")
        self.ped_zone = Polygon(np.zeros((4, 2)), closed=True, fc="#d62728", alpha=0.08, zorder=2)
        self.haz_zone = Polygon(np.zeros((4, 2)), closed=True, fc="#ff7f0e", alpha=0.06, zorder=2)
        self.ego = Polygon(np.zeros((4, 2)), closed=True, fc="#2ca02c", ec="k", lw=1.0, zorder=6)
        for p in (self.ped_zone, self.haz_zone, self.ego):
            ax.add_patch(p)
        (self.heading,) = ax.plot([], [], color="k", lw=1.0, zorder=7)
        (self.wheels,) = ax.plot([], [], color="#d62728", lw=2.5, zorder=7)
        (self.look_line,) = ax.plot([], [], color="#e377c2", lw=1.0, ls="--", zorder=5)
        (self.look_pt,) = ax.plot([], [], "o", color="#e377c2", ms=5, zorder=5, label="lookahead")
        self.obj_scatter = ax.scatter([], [], s=40, marker="s", zorder=8, label="objects")
        self.obs_circles = LineCollection([], colors="#9467bd", linewidths=0.8, zorder=5)
        ax.add_collection(self.obs_circles)
        (self.goal,) = ax.plot([], [], marker="*", color="#1f77b4", ms=14, zorder=6, ls="")
        self._rotated += [
            self.route_line,
            self.cand,
            self.traj_line,
            self.trail,
            self.ped_zone,
            self.haz_zone,
            self.ego,
            self.heading,
            self.wheels,
            self.look_line,
            self.look_pt,
            self.obj_scatter,
            self.obs_circles,
            self.goal,
        ]
        ax.legend(loc="upper left", fontsize=7, framealpha=0.8)

        self.ax_text.axis("off")
        self.text = self.ax_text.text(
            0.0,
            1.0,
            "",
            va="top",
            ha="left",
            family="monospace",
            fontsize=8.2,
            transform=self.ax_text.transAxes,
        )
        self.state_badge = self.ax_text.text(
            1.0,
            1.0,
            "",
            va="top",
            ha="right",
            fontsize=13,
            weight="bold",
            transform=self.ax_text.transAxes,
            bbox={"boxstyle": "round", "fc": "#eeeeee"},
        )

        history_len = int(self.vis.history_s * self.vis.rate_hz) + 1
        self.hist: dict[str, deque[float]] = {
            k: deque(maxlen=history_len)
            for k in ("t", "v", "v_ref", "steer", "raw", "cte", "level", "brake", "x", "y")
        }
        (self.l_v,) = self.ax_speed.plot([], [], label="speed")
        (self.l_vref,) = self.ax_speed.plot([], [], "--", label="target")
        self.ax_speed.set_title("speed [km/h]", fontsize=9)
        self.ax_speed.legend(fontsize=7, loc="lower left")
        (self.l_steer,) = self.ax_steer.plot([], [], label="command")
        (self.l_raw,) = self.ax_steer.plot([], [], ":", label="raw")
        self.ax_steer.set_title("steering [deg, left +]", fontsize=9)
        self.ax_steer.legend(fontsize=7, loc="lower left")
        (self.l_cte,) = self.ax_cte.plot([], [], color="#d62728")
        self.ax_cte.axhline(0.0, color="k", lw=0.5)
        self.ax_cte.set_title("cross-track error [m, left +]", fontsize=9)
        (self.l_level,) = self.ax_level.step([], [], where="post", label="level")
        (self.l_brake,) = self.ax_level.step([], [], where="post", color="#d62728", label="brake")
        self.ax_level.set_title("speed level / brake", fontsize=9)
        self.ax_level.set_ylim(-0.5, 10.5)
        self.ax_level.legend(fontsize=7, loc="upper left")
        for a in (self.ax_speed, self.ax_steer, self.ax_cte, self.ax_level):
            a.grid(True, lw=0.3)
            a.tick_params(labelsize=7)

    # ------------------------------------------------------------------ helpers
    def _body_to_map(self, pose: SE2, pts: list[tuple[float, float]]) -> NDArray[np.float64]:
        return pose.apply(np.asarray(pts, dtype=np.float64))

    def _zone(self, pose: SE2, length: float, half_width: float) -> NDArray[np.float64]:
        return self._body_to_map(
            pose,
            [(0.0, -half_width), (length, -half_width), (length, half_width), (0.0, half_width)],
        )

    # ------------------------------------------------------------------ update
    def update(self, s: DebugSnapshot) -> None:
        from matplotlib.transforms import Affine2D

        v = self.cfg.vehicle
        self.route_line.set_data(*_split(s.route_xy))
        self.cand.set_segments(
            [np.asarray(c) for c in s.candidates_xy if len(c) > 1]
            if self.vis.show_candidates
            else []
        )
        self.traj_line.set_data(*_split(s.trajectory_xy))
        if s.route_xy:
            self.goal.set_data([s.route_xy[-1][0]], [s.route_xy[-1][1]])
        if s.objects:
            self.obj_scatter.set_offsets([(o.x, o.y) for o in s.objects])
            self.obj_scatter.set_color(
                [CLASS_COLORS.get(o.object_class, "#7f7f7f") for o in s.objects]
            )
        else:
            self.obj_scatter.set_offsets(np.zeros((0, 2)))
        r = self.cfg.planning.collision.robot_radius_m
        th = np.linspace(0.0, 2 * math.pi, 25)
        self.obs_circles.set_segments(
            [np.column_stack((x + r * np.cos(th), y + r * np.sin(th))) for x, y in s.obstacles_xy]
        )

        if s.ego is not None:
            pose = s.ego.to_se2()
            front = v.length_m - v.rear_overhang_m
            self.ego.set_xy(
                self._body_to_map(
                    pose,
                    [
                        (-v.rear_overhang_m, -v.width_m / 2),
                        (front, -v.width_m / 2),
                        (front, v.width_m / 2),
                        (-v.rear_overhang_m, v.width_m / 2),
                    ],
                )
            )
            self.heading.set_data(
                *_split(self._body_to_map(pose, [(0.0, 0.0), (front + 1.5, 0.0)]))
            )
            steer = math.radians(s.steer_deg)
            wl = 0.5
            wheel = [
                (v.wheelbase_m - wl * math.cos(steer), -wl * math.sin(steer)),
                (v.wheelbase_m + wl * math.cos(steer), wl * math.sin(steer)),
            ]
            self.wheels.set_data(*_split(self._body_to_map(pose, wheel)))
            b = self.cfg.planning.behavior
            self.ped_zone.set_xy(
                self._zone(pose, b.pedestrian_zone.length_m, b.pedestrian_zone.half_width_m)
            )
            self.haz_zone.set_xy(
                self._zone(pose, b.hazard_zone.length_m, b.hazard_zone.half_width_m)
            )
            if s.lookahead_xy is not None:
                lx, ly = s.lookahead_xy
                self.look_pt.set_data([lx], [ly])
                self.look_line.set_data([pose.x, lx], [pose.y, ly])
            else:
                self.look_pt.set_data([], [])
                self.look_line.set_data([], [])
            self._view(pose)

        h = self.hist
        for key, val in (
            ("t", s.t),
            ("v", s.speed_mps * 3.6),
            ("v_ref", s.target_speed_mps * 3.6),
            ("steer", s.steer_deg),
            ("raw", s.raw_steer_deg),
            ("cte", s.cross_track_m),
            ("level", float(s.speed_level)),
            ("brake", 10.0 if s.brake else 0.0),
            ("x", s.ego.x if s.ego else math.nan),
            ("y", s.ego.y if s.ego else math.nan),
        ):
            h[key].append(val)
        self.trail.set_data(list(h["x"]), list(h["y"]))
        t = list(h["t"])
        for line, key in (
            (self.l_v, "v"),
            (self.l_vref, "v_ref"),
            (self.l_steer, "steer"),
            (self.l_raw, "raw"),
            (self.l_cte, "cte"),
            (self.l_level, "level"),
            (self.l_brake, "brake"),
        ):
            line.set_data(t, list(h[key]))
        for a in (self.ax_speed, self.ax_steer, self.ax_cte, self.ax_level):
            a.relim()
            a.autoscale_view(scalex=True, scaley=a is not self.ax_level)

        self.text.set_text(self.status_text(s))
        self.state_badge.set_text(s.state)
        self.state_badge.get_bbox_patch().set_facecolor(STATE_COLORS.get(s.state, "#dddddd"))
        if self.vis.follow_heading and s.ego is not None:
            tr = Affine2D().rotate_around(s.ego.x, s.ego.y, math.pi / 2 - s.ego.yaw)
            for artist in self._rotated:
                artist.set_transform(tr + self.ax.transData)

    def _view(self, pose: SE2) -> None:
        vis = self.vis
        if vis.follow_heading:
            self.ax.set_xlim(pose.x - vis.view_side_m, pose.x + vis.view_side_m)
            self.ax.set_ylim(pose.y - vis.view_behind_m, pose.y + vis.view_ahead_m)
            return
        shift = (vis.view_ahead_m - vis.view_behind_m) / 2.0
        cx, cy = pose.x + shift * math.cos(pose.yaw), pose.y + shift * math.sin(pose.yaw)
        half = max(vis.view_side_m, (vis.view_ahead_m + vis.view_behind_m) / 2.0)
        self.ax.set_xlim(cx - half, cx + half)
        self.ax.set_ylim(cy - half, cy + half)

    @staticmethod
    def status_text(s: DebugSnapshot) -> str:
        rejected = ", ".join(f"{k} {v}" for k, v in s.planner_rejected.items()) or "-"
        reasons = "; ".join(s.decision_reasons) or "-"
        lines = [
            f"t = {s.t:8.2f} s   destination: {s.destination or '-'}   "
            f"goal in {_fmt(s.distance_to_goal_m, '.1f', ' m')}",
            f"reason : {s.state_reason}",
            f"message: {s.operator_message}",
            "",
            f"LOCALIZATION {s.localization:<9} fix {s.fix_quality:<10} "
            f"v = {s.speed_mps * 3.6:4.1f} km/h   "
            f"camera fallback: {'ON' if s.use_road_following else 'off'}",
            f"PLANNER      {s.planner_status:<22} {_fmt(s.planner_time_ms, '.1f', ' ms')}  "
            f"feasible {s.planner_feasible}/{s.planner_candidates}",
            f"             s = {_fmt(s.frenet_s, '.1f')} m  d = {_fmt(s.frenet_d)} m  "
            f"rejected: {rejected}",
            f"DECISION     {s.longitudinal_mode} / {s.lateral_source}   "
            f"target {s.target_speed_mps * 3.6:.1f} km/h",
            f"             {reasons}",
            f"CONTROLLER   {s.controller_status:<22} steer {s.steer_deg:+5.1f} deg "
            f"(raw {_fmt(s.raw_steer_deg, '+.1f')})",
            f"             level {s.speed_level:2d}  brake {int(s.brake)}  "
            f"STM32 frame {s.actuator_frame}",
            f"TRACKING     cte {_fmt(s.cross_track_m, '+.2f', ' m')}   "
            f"heading error {_fmt(s.heading_error_deg, '+.1f', ' deg')}",
            f"PERCEPTION   {len(s.objects)} object(s)  "
            f"age {_fmt(s.perception_age_s, '.2f', ' s')}  "
            f"road error {_fmt(s.road_error_px, '+.0f', ' px')}",
            f"FAULTS       {'; '.join(s.faults) or 'none'}",
        ]
        if s.metrics:
            keys = (
                "planning.cycle",
                "step.control",
                "step.localization",
                "perception",
                "control.abs",
                "rate.",
                "step.system",
            )
            words = [w for w in s.metrics.split() if w.startswith(keys)]
            for i in range(0, len(words), 2):
                prefix = "METRICS      " if i == 0 else "             "
                lines.append(prefix + "  ".join(words[i : i + 2]))
        return "\n".join(lines)


def _split(pts: Any) -> tuple[list[float], list[float]]:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return [], []
    return list(arr[:, 0]), list(arr[:, 1])


def render_snapshot(
    snapshots: list[DebugSnapshot], cfg: StackConfig, hd_map: HDMap | None, path: Path
) -> None:
    """Headless PNG of a (sequence of) snapshot(s) - the last one is drawn on the map."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16, 9), dpi=100)
    FigureCanvasAgg(fig)
    viewer = DebugViewer(fig, cfg, hd_map)
    for snap in snapshots:
        viewer.update(snap)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def run_viewer(stack: Stack, duration: float) -> None:
    """Interactive viewer in the main thread (drives the simulation in sim mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    from rtkad.runtime.executor import SequentialExecutor

    cfg = stack.cfg
    fig = plt.figure("rtkad debug viewer", figsize=(16, 9))
    viewer = DebugViewer(fig, cfg, stack.hd_map)
    period = 1.0 / cfg.visualization.rate_hz
    buttons: list[Any] = []

    def add_button(i: int, label: str, cb: Any) -> None:
        bax = fig.add_axes((0.01 + i * 0.062, 0.015, 0.058, 0.04))
        btn = Button(bax, label)
        btn.label.set_fontsize(7)
        btn.on_clicked(cb)
        buttons.append(btn)

    dests = sorted(stack.hd_map.destinations) if stack.hd_map is not None else []
    for i, d in enumerate(dests):
        add_button(i, d, lambda _e, d=d: stack.command(CommandType.SET_DESTINATION, destination=d))
    ops = [
        ("start", CommandType.START_AUTONOMOUS),
        ("stop", CommandType.STOP_AUTONOMOUS),
        ("pause", CommandType.PAUSE),
        ("resume", CommandType.RESUME),
        ("E-STOP", CommandType.EMERGENCY_STOP),
        ("reset", CommandType.RESET_EMERGENCY),
    ]
    for j, (label, ctype) in enumerate(ops):
        add_button(len(dests) + j, label, lambda _e, c=ctype: stack.command(c))

    sequential = isinstance(stack.executor, SequentialExecutor)
    if not sequential:
        stack.executor.start()

    def tick() -> None:
        if sequential and stack.clock.now() < duration:
            assert isinstance(stack.executor, SequentialExecutor)
            stack.executor.run_for(period)
        viewer.update(
            collect_snapshot(stack.bus, stack.clock.now(), stack.metrics.format_summary())
        )
        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=int(period * 1000))
    timer.add_callback(tick)
    timer.start()
    plt.show()
    timer.stop()
