#!/usr/bin/env python3
"""Offline analysis of a recorded run (``rtkad --record run.jsonl``).

Usage::

    python tools/plot_run.py recordings/run.jsonl -o recordings/run.png

Produces one figure: driven path over the route (coloured by system state), speed vs
target, steering command vs raw pure-pursuit output, cross-track error, speed level /
brake and the planner cycle time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rtkad.visualization.recorder import load_recording
from rtkad.visualization.viewer import STATE_COLORS


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    args = ap.parse_args()
    rows = load_recording(args.recording)
    if not rows:
        print("empty recording", file=sys.stderr)
        return 1
    t = col(rows, "t")
    ego = [r.get("ego") or {} for r in rows]
    x = np.array([e.get("x", np.nan) for e in ego], dtype=float)
    y = np.array([e.get("y", np.nan) for e in ego], dtype=float)
    states = [r["state"] for r in rows]

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.6, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    route = next((r["route_xy"] for r in reversed(rows) if r.get("route_xy")), [])
    if route:
        rx, ry = np.array(route).T
        ax.plot(rx, ry, color="#1f77b4", lw=6, alpha=0.2, label="route")
    for st in dict.fromkeys(states):
        m = np.array([s == st for s in states])
        ax.scatter(x[m], y[m], s=4, color=STATE_COLORS.get(st, "#555555"), label=st)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, lw=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{args.recording.name}: driven path by system state")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")

    panels = [
        (
            "speed [km/h]",
            [
                ("speed", col(rows, "speed_mps") * 3.6),
                ("target", col(rows, "target_speed_mps") * 3.6),
            ],
        ),
        (
            "steering [deg, left +]",
            [("command", col(rows, "steer_deg")), ("raw", col(rows, "raw_steer_deg"))],
        ),
        ("cross-track error [m]", [("cte", col(rows, "cross_track_m"))]),
        (
            "speed level / brake",
            [("level", col(rows, "speed_level")), ("brake x10", col(rows, "brake") * 10)],
        ),
        ("planner cycle [ms]", [("planning", col(rows, "planner_time_ms"))]),
        ("Frenet d [m]", [("d", col(rows, "frenet_d"))]),
    ]
    for i, (title, series) in enumerate(panels):
        a = fig.add_subplot(gs[i % 3, 1 + i // 3])
        for label, values in series:
            a.plot(t, values, label=label, lw=1.0)
        a.set_title(title, fontsize=9)
        a.grid(True, lw=0.3)
        a.tick_params(labelsize=7)
        if len(series) > 1:
            a.legend(fontsize=7)
    fig.tight_layout()
    out = args.output or args.recording.with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
