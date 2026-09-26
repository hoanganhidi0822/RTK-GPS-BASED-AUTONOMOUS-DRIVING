"""Command line entry point.

Examples::

    rtkad --profile sim --destination go --headless          # fast deterministic simulation
    rtkad --profile sim --destination khu_d                  # simulation with live viewer
    rtkad --profile replay                                   # replay a recorded GNSS log
    rtkad --profile vehicle                                  # real vehicle (serial + camera)
    rtkad --profile sim --set planning.frenet.dt_s=0.2       # override any parameter
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
from pathlib import Path
from typing import Any

from rtkad.common.errors import RtkadError
from rtkad.common.log import get_logger, setup_logging
from rtkad.config.loader import deep_merge, load_config, parse_override
from rtkad.config.schema import ProfileMode
from rtkad.msgs.system import SystemState
from rtkad.runtime.executor import SequentialExecutor

log = get_logger("rtkad.app")
TERMINAL = (SystemState.COMPLETED, SystemState.FAILED, SystemState.EMERGENCY_STOP)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rtkad", description="RTK-GPS autonomous driving stack")
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--profile", default="sim", help="sim | vehicle | replay (configs/profiles)")
    p.add_argument("--destination", default=None, help="destination key from the map")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a configuration value (repeatable)",
    )
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    p.add_argument("--headless", action="store_true", help="no viewer")
    p.add_argument("--realtime", action="store_true", help="simulation in real time (threads)")
    p.add_argument("--record", type=Path, default=None, help="write debug snapshots (JSONL)")
    p.add_argument("--log-level", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides: dict[str, Any] = {}
    for item in args.set:
        overrides = deep_merge(overrides, parse_override(item))
    if args.destination:
        overrides = deep_merge(overrides, {"route": {"default_destination": args.destination}})
    if args.record:
        overrides = deep_merge(overrides, {"visualization": {"record_file": str(args.record)}})
    try:
        cfg = load_config(args.config_dir, args.profile, overrides)
    except RtkadError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    setup_logging(args.log_level or cfg.runtime.log_level, json_file=cfg.runtime.log_json_file)

    from rtkad.app.stack import build_stack

    viewer = not args.headless and cfg.visualization.enabled
    realtime = args.realtime or (viewer and cfg.profile.mode is not ProfileMode.SIM)
    try:
        stack = build_stack(cfg, realtime=realtime)
    except RtkadError as exc:
        log.critical("startup failed: %s", exc)
        return 2

    from rtkad.visualization.recorder import attach_recorder

    recorder = attach_recorder(stack)
    duration = math.inf if args.duration is None else args.duration
    try:
        if viewer:
            from rtkad.visualization.viewer import run_viewer

            run_viewer(stack, duration)
        elif isinstance(stack.executor, SequentialExecutor):
            stack.executor.run_until(
                lambda: stack.state in TERMINAL or _replay_done(stack),
                timeout=duration if math.isfinite(duration) else 3600.0,
            )
        else:
            executor = stack.executor
            executor.start()
            signal.signal(signal.SIGTERM, lambda *_: executor.request_stop())
            try:
                executor.wait(None if math.isinf(duration) else duration)
            except KeyboardInterrupt:
                log.info("interrupted")
    finally:
        stack.shutdown()
        if recorder is not None:
            recorder.close()
    log.info(
        "final state %s after %.1fs | %s",
        stack.state.value,
        stack.clock.now(),
        stack.metrics.format_summary(),
    )
    return 0 if stack.state is not SystemState.FAILED else 1


def _replay_done(stack: Any) -> bool:
    replay = stack.extras.get("replay")
    return bool(replay is not None and replay.finished)


if __name__ == "__main__":
    raise SystemExit(main())
