"""Replay of the recorded 107 s campus drive through the complete stack (dry-run actuator)."""

from __future__ import annotations

from sim_harness import REPO

from rtkad.app.stack import build_stack
from rtkad.config.loader import load_config
from rtkad.drivers.stm32 import DryRunActuator, decode_frame
from rtkad.msgs.planning import PlannerStatus
from rtkad.msgs.system import SystemState
from rtkad.runtime import topics
from rtkad.runtime.module import Health


def test_replay_recorded_drive() -> None:
    cfg = load_config(
        REPO / "configs",
        "replay",
        {"route": {"default_destination": "khu_d"}, "runtime": {"metrics_log_period_s": 1e6}},
    )
    stack = build_stack(cfg)
    replay = stack.extras["replay"]
    states: list[SystemState] = []
    planner_ok = 0

    def done() -> bool:
        nonlocal planner_ok
        states.append(stack.state)
        out = stack.bus.topic(topics.PLANNER_OUTPUT).latest()
        planner_ok += int(out is not None and out.status is PlannerStatus.OK)
        return bool(replay.finished)

    assert stack.executor.run_until(done, timeout=200.0)
    assert all(r.health is not Health.FAILED for r in stack.health.snapshot().values())
    # the recording starts at Khu C facing south on lane T_A_BB -> a route is found
    assert SystemState.READY in states or SystemState.TRACKING in states
    # the recording contains RTK float / weak segments -> camera fallback requested
    assert SystemState.DEGRADED in states or SystemState.SAFETY_STOP in states
    assert planner_ok > 100
    actuator = stack.extras["actuator"]
    assert isinstance(actuator, DryRunActuator)
    assert actuator.frames
    for frame in actuator.frames:
        steer, level, _ = decode_frame(frame)  # every frame is well formed
        assert -35 <= steer <= 35
        assert 0 <= level <= 10
