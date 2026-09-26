"""Helpers for deterministic closed-loop simulation tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rtkad.app.sim_wiring import SimHandles
from rtkad.app.stack import Stack, build_stack
from rtkad.common.geometry import polyline_arc_length, project_to_polyline
from rtkad.config.loader import deep_merge, load_config
from rtkad.msgs.system import SystemState
from rtkad.runtime import topics
from rtkad.runtime.module import Module

REPO = Path(__file__).resolve().parents[2]
TERMINAL = (SystemState.COMPLETED, SystemState.FAILED, SystemState.EMERGENCY_STOP)


@dataclass
class Trace:
    t: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    v: list[float] = field(default_factory=list)
    state: list[SystemState] = field(default_factory=list)
    level: list[int] = field(default_factory=list)
    brake: list[bool] = field(default_factory=list)
    cte: list[float] = field(default_factory=list)
    lateral: list[str] = field(default_factory=list)
    route_offset: list[float] = field(default_factory=list)  # |distance to the route| [m]

    def states(self) -> list[SystemState]:
        """Distinct consecutive states."""
        out: list[SystemState] = []
        for s in self.state:
            if not out or out[-1] is not s:
                out.append(s)
        return out

    def max_abs_cte(self, after_s: float = 5.0) -> float:
        vals = [
            abs(c)
            for t, c in zip(self.t, self.cte, strict=True)
            if t > after_s and not math.isnan(c)
        ]
        return max(vals) if vals else 0.0

    def distance(self) -> float:
        return float(np.sum(np.hypot(np.diff(self.x), np.diff(self.y))))


class Probe(Module):
    name = "test_probe"
    critical = False

    def __init__(self, stack: Stack) -> None:
        self.stack = stack
        self.trace = Trace()

    def step(self, now: float) -> None:
        sim = self.stack.sim
        assert isinstance(sim, SimHandles)
        truth = sim.world.truth
        cmd = self.stack.bus.topic(topics.CONTROL_COMMAND).latest()
        tr = self.trace
        tr.t.append(now)
        tr.x.append(truth.x)
        tr.y.append(truth.y)
        tr.v.append(truth.v)
        tr.state.append(self.stack.state)
        tr.level.append(cmd.speed_level if cmd else 0)
        tr.brake.append(cmd.brake if cmd else False)
        tr.cte.append(cmd.debug.cross_track_error_m if cmd else math.nan)
        tr.lateral.append(cmd.lateral_source.value if cmd else "")
        route = self.stack.bus.topic(topics.ROUTE).latest()
        if route is None:
            tr.route_offset.append(math.nan)
        else:
            pts = np.asarray(route.points)
            proj = project_to_polyline(pts, polyline_arc_length(pts), (truth.x, truth.y))
            tr.route_offset.append(proj.distance)


def make_sim(overrides: dict[str, Any] | None = None) -> tuple[Stack, Probe]:
    base = {"runtime": {"metrics_log_period_s": 1e6}, "hmi": {"poi_announcements": True}}
    cfg = load_config(REPO / "configs", "sim", deep_merge(base, overrides or {}))
    stack = build_stack(cfg)
    probe = Probe(stack)
    stack.executor.groups[0].add(probe)
    return stack, probe


def run(stack: Stack, timeout: float, until=None) -> bool:  # type: ignore[no-untyped-def]
    predicate = until or (lambda: stack.state in TERMINAL)
    return stack.executor.run_until(predicate, timeout=timeout)
