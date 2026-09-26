from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from sim_harness import REPO, make_sim, run

from rtkad.app.cli import main
from rtkad.visualization.recorder import load_recording
from rtkad.visualization.snapshot import collect_snapshot
from rtkad.visualization.viewer import DebugViewer, render_snapshot


def test_snapshot_render_and_json(tmp_path: Path) -> None:
    stack, _ = make_sim(
        {
            "route": {"default_destination": "khu_d"},
            "simulation": {
                "obstacles": [
                    {"object_class": "vehicle", "lane_id": "T_A_BB", "x_m": 40.0, "y_m": 0.0}
                ]
            },
        }
    )
    snaps = []
    run(
        stack,
        timeout=20.0,
        until=lambda: (
            snaps.append(collect_snapshot(stack.bus, stack.clock.now(), "planning.cycle=1/2ms"))
            or stack.clock.now() > 12.5
        ),
    )
    last = snaps[-1]
    assert last.state == "TRACKING"
    assert last.trajectory_xy
    assert last.route_xy
    assert last.candidates_xy
    assert last.objects
    assert last.objects[0].object_class == "vehicle"
    assert last.obstacles_xy
    assert len(last.actuator_frame) == 7
    json.dumps(last.to_json())  # serialisable (NaN/inf mapped to null)
    text = DebugViewer.status_text(last)
    assert "PLANNER" in text
    assert "collision" in text
    out = tmp_path / "frame.png"
    render_snapshot(snaps, stack.cfg, stack.hd_map, out)
    assert out.stat().st_size > 50_000


def test_cli_headless_run_with_recording(tmp_path: Path) -> None:
    rec = tmp_path / "run.jsonl"
    code = main(
        [
            "--config-dir",
            str(REPO / "configs"),
            "--profile",
            "sim",
            "--destination",
            "khu_d",
            "--headless",
            "--record",
            str(rec),
            "--set",
            "runtime.metrics_log_period_s=1000",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0
    rows = load_recording(rec)
    assert rows[-1]["state"] == "COMPLETED"
    assert len(rows) > 400


def test_cli_rejects_bad_configuration(capsys) -> None:  # type: ignore[no-untyped-def]
    code = main(
        [
            "--config-dir",
            str(REPO / "configs"),
            "--profile",
            "sim",
            "--headless",
            "--set",
            "planning.frenet.dt_s=-1",
        ]
    )
    assert code == 2
    assert "dt_s must be > 0" in capsys.readouterr().err
