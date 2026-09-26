#!/usr/bin/env python3
"""Performance comparison: legacy prototype vs refactored stack (same inputs, same machine).

Measures the CPU-side pieces that can run without hardware:

* reference line construction (cubic spline) for a real campus route;
* Frenet state estimation (legacy global brute force vs windowed projection);
* one Frenet planning cycle with obstacles;
* pure pursuit;
* a complete closed-loop autonomy cycle in simulation (per module).

Usage::

    python tools/benchmark.py [--repeat 50] [--markdown docs/benchmarks.md]
"""

from __future__ import annotations

import argparse
import platform
import resource
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from legacy_support import legacy_frenet  # noqa: E402
from rtkad.app.stack import build_stack  # noqa: E402
from rtkad.common.log import setup_logging  # noqa: E402
from rtkad.config.loader import load_config  # noqa: E402
from rtkad.config.schema import CollisionConfig, FrenetConfig  # noqa: E402
from rtkad.control.pure_pursuit import PurePursuit  # noqa: E402
from rtkad.mapping.io import load_map  # noqa: E402
from rtkad.mapping.query import MapQuery  # noqa: E402
from rtkad.planning.frenet.planner import FrenetPlanner, FrenetStart  # noqa: E402
from rtkad.planning.reference_line import ReferenceLine  # noqa: E402
from rtkad.routing.router import LaneGraphRouter  # noqa: E402
from rtkad.runtime.executor import SequentialExecutor  # noqa: E402


def timeit(fn: Callable[[], object], repeat: int) -> tuple[float, float]:
    """(median, p95) wall time in milliseconds."""
    fn()  # warm-up
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return statistics.median(samples), samples[min(len(samples) - 1, int(0.95 * len(samples)))]


def campus_route() -> np.ndarray:
    hd = load_map(ROOT / "data/maps/hcmute_campus/map.yaml")
    lane = hd.lanes["T_A_BB"]
    x, y = lane.point_at(10.0)
    route = LaneGraphRouter(MapQuery(hd)).plan(x, y, lane.heading_at(10.0), "go")
    return np.asarray(route.points)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=50)
    ap.add_argument("--markdown", type=Path, default=None)
    args = ap.parse_args()
    setup_logging("ERROR")
    fot = legacy_frenet()
    pts = campus_route()
    wx, wy = list(pts[:, 0]), list(pts[:, 1])
    rows: list[tuple[str, str, str, str]] = []

    def add(name: str, legacy: tuple[float, float] | None, new: tuple[float, float]) -> None:
        leg = "-" if legacy is None else f"{legacy[0]:.2f} / {legacy[1]:.2f}"
        speed = "-" if legacy is None else f"{legacy[0] / new[0]:.1f}x"
        rows.append((name, leg, f"{new[0]:.2f} / {new[1]:.2f}", speed))

    n_ref = len(pts)
    add(
        f"reference line build ({n_ref} pts, {ReferenceLine(pts).length:.0f} m)",
        timeit(lambda: fot.generate_target_course(wx, wy), max(3, args.repeat // 10)),
        timeit(lambda: ReferenceLine(pts), max(3, args.repeat // 10)),
    )
    _, _, _, _, csp = fot.generate_target_course(wx, wy)
    ref = ReferenceLine(pts)
    s_true = 300.0
    x, y = ref.point(s_true)
    add(
        "Frenet state estimation (projection)",
        timeit(lambda: fot.cartesian_to_frenet(x + 0.5, y, 0.0, csp), args.repeat),
        timeit(lambda: ref.project(x + 0.5, y, s_hint=s_true - 0.3, window=15.0), args.repeat),
    )
    ox, oy = ref.point(s_true + 12.0)
    ob = np.array([[ox, oy], [ox + 6.0, oy + 6.0]])
    planner = FrenetPlanner(FrenetConfig(include_zero_offset=False), CollisionConfig())
    add(
        f"Frenet planning cycle ({planner.num_candidates} candidates, 2 obstacles)",
        timeit(
            lambda: fot.frenet_optimal_planning(csp, s_true, 2.8, 0.2, 0.0, 0.0, ob), args.repeat
        ),
        timeit(lambda: planner.plan(ref, FrenetStart(s_true, 2.8, 0.2, 0.0, 0.0), ob), args.repeat),
    )
    best = planner.plan(ref, FrenetStart(s_true, 2.8, 0.2, 0.0, 0.0), np.zeros((0, 2))).best
    assert best is not None
    path = SimpleNamespace(x=list(best.x), y=list(best.y))
    xy = np.column_stack((best.x, best.y))
    pp = PurePursuit(4.5, 1.8, np.radians(30.0))
    add(
        "pure pursuit",
        timeit(
            lambda: fot.pure_pursuit_control_frenet(0, 0, path, x, y, 0.0, 4.5, 1.8), args.repeat
        ),
        timeit(lambda: pp.compute(x, y, 0.0, xy), args.repeat),
    )

    # closed-loop autonomy cycle in simulation
    cfg = load_config(
        ROOT / "configs",
        "sim",
        {"route": {"default_destination": "go"}, "runtime": {"metrics_log_period_s": 1e6}},
    )
    stack = build_stack(cfg)
    assert isinstance(stack.executor, SequentialExecutor)
    t0 = time.perf_counter()
    stack.executor.run_for(120.0)
    wall = time.perf_counter() - t0
    snap = stack.metrics.snapshot()["stats"]
    assert isinstance(snap, dict)
    cycle_rows = []
    total = 0.0
    for name in sorted(snap):
        if name.startswith("step.") and snap[name] is not None:
            s = snap[name]
            total += s.mean
            cycle_rows.append((name[5:], f"{s.mean * 1e3:.2f}", f"{s.p95 * 1e3:.2f}"))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    lines = [
        "# Benchmarks",
        "",
        f"Machine: `{platform.processor() or platform.machine()}`, Python "
        f"{platform.python_version()}, numpy {np.__version__}. "
        f"Generated by `python tools/benchmark.py` ({args.repeat} repetitions).",
        "",
        "## Legacy prototype vs refactored stack (median / p95 in ms)",
        "",
        "| operation | legacy | new | speed-up |",
        "|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows],
        "",
        "The Frenet planner produces identical paths and costs to the legacy planner "
        "(see `tests/unit/test_planning.py::test_frenet_planner_matches_legacy`).",
        "",
        "## Closed-loop autonomy cycle in simulation (10 Hz budget = 100 ms)",
        "",
        f"120 s of simulated driving on the campus route computed in {wall:.1f} s "
        f"({120.0 / wall:.0f}x real time); peak RSS {rss_mb:.0f} MB.",
        "",
        "| module | mean [ms] | p95 [ms] |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in cycle_rows],
        f"| **total per cycle** | **{total * 1e3:.2f}** | |",
        "",
        "Not measurable without the vehicle: neural network inference (YOLO11n, Depth "
        "Anything V2-S, SegFormer-B0 on the RTX 3050 Ti) and serial I/O latency. The "
        "perception service records `perception.latency` and per-model `ModelDiagnostics` "
        "(load, warm-up, mean/last latency) at runtime for that purpose.",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
