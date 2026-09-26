#!/usr/bin/env python3
"""Run a simulation scenario headlessly and render the debug viewer at given times.

Usage::

    python tools/render_scenario.py --destination khu_d --obstacle vehicle:T_A_BB:40:0 \
        --at 18 --out docs/images/viewer_obstacle.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtkad.app.stack import build_stack  # noqa: E402
from rtkad.common.log import setup_logging  # noqa: E402
from rtkad.config.loader import load_config  # noqa: E402
from rtkad.runtime.executor import SequentialExecutor  # noqa: E402
from rtkad.visualization.snapshot import collect_snapshot  # noqa: E402
from rtkad.visualization.viewer import render_snapshot  # noqa: E402


def parse_obstacle(spec: str) -> dict[str, object]:
    cls, lane, s, d, *rest = spec.split(":")
    out: dict[str, object] = {
        "object_class": cls,
        "lane_id": lane,
        "x_m": float(s),
        "y_m": float(d),
    }
    if rest:
        out["vy_mps"] = float(rest[0])
    if len(rest) > 1:
        out["appear_s"] = float(rest[1])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--destination", default="khu_d")
    ap.add_argument(
        "--obstacle",
        action="append",
        default=[],
        help="class:lane:s:lateral[:lateral_speed[:appear_s]]",
    )
    ap.add_argument("--rtk-loss", default=None, help="start:end seconds of RTK float")
    ap.add_argument("--at", type=float, required=True, help="simulation time to render [s]")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    setup_logging("WARNING")
    sim: dict[str, object] = {"obstacles": [parse_obstacle(o) for o in args.obstacle]}
    if args.rtk_loss:
        a, b = (float(v) for v in args.rtk_loss.split(":"))
        sim["fix_quality_windows"] = [{"start_s": a, "end_s": b, "quality": "rtk_float"}]
    cfg = load_config(
        ROOT / "configs",
        "sim",
        {
            "route": {"default_destination": args.destination},
            "simulation": sim,
            "runtime": {"metrics_log_period_s": 1e6},
        },
    )
    stack = build_stack(cfg)
    assert isinstance(stack.executor, SequentialExecutor)
    snaps = []
    period = 1.0 / cfg.visualization.rate_hz
    while stack.clock.now() < args.at:
        stack.executor.run_for(period)
        snaps.append(collect_snapshot(stack.bus, stack.clock.now(), stack.metrics.format_summary()))
    render_snapshot(snaps, cfg, stack.hd_map, args.out)
    stack.shutdown()
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
