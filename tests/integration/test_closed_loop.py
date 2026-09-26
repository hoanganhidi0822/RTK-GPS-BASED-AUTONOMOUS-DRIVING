"""Deterministic closed-loop scenarios on the campus map (simulation profile)."""

from __future__ import annotations

import math

import pytest
from sim_harness import make_sim, run

from rtkad.app.sim_wiring import SimHandles
from rtkad.msgs.system import CommandType, SystemState

S = SystemState


def events(stack) -> list[str]:  # type: ignore[no-untyped-def]
    return [e.name for e in stack.event_log.drain()]


def test_nominal_route_to_khu_d() -> None:
    stack, probe = make_sim({"route": {"default_destination": "khu_d"}})
    assert run(stack, timeout=120.0)
    tr = probe.trace
    assert stack.state is S.COMPLETED
    assert tr.states() == [S.IDLE, S.TRACKING, S.COMPLETED]  # probe runs after the system
    assert tr.max_abs_cte() < 0.3
    assert 100.0 < tr.distance() < 130.0
    kmh = [v * 3.6 for v, s in zip(tr.v, tr.state, strict=True) if s is S.TRACKING]
    assert 7.0 < max(kmh) < 10.5  # the speed-level regulator keeps the 8-10 km/h band
    assert "destination_reached" in events(stack)
    assert tr.brake[-1]  # HOLD with brake at the destination
    assert tr.v[-1] < 1.5


@pytest.mark.slow
def test_long_route_through_junctions() -> None:
    stack, probe = make_sim({"route": {"default_destination": "go"}})
    assert run(stack, timeout=400.0)
    assert stack.state is S.COMPLETED
    assert probe.trace.max_abs_cte() < 0.6
    assert probe.trace.distance() > 550.0


def test_static_obstacle_is_avoided() -> None:
    parked = {"object_class": "vehicle", "lane_id": "T_A_BB", "x_m": 40.0, "y_m": 0.0}
    stack, probe = make_sim(
        {"route": {"default_destination": "khu_d"}, "simulation": {"obstacles": [parked]}}
    )
    assert run(stack, timeout=150.0)
    assert stack.state is S.COMPLETED
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    assert sim.world.min_actor_distance > 1.0
    # the vehicle left the recorded line to pass the parked car, then came back
    assert max(o for o in probe.trace.route_offset if not math.isnan(o)) > 1.5
    assert probe.trace.route_offset[-1] < 0.5


def test_pedestrian_crossing_stop_and_resume() -> None:
    walker = {
        "object_class": "pedestrian",
        "lane_id": "T_A_BB",
        "x_m": 45.0,
        "y_m": -4.0,
        "vy_mps": 0.4,  # slowly crosses from right to left
        "appear_s": 8.0,
        "disappear_s": 30.0,
    }
    stack, probe = make_sim(
        {"route": {"default_destination": "khu_d"}, "simulation": {"obstacles": [walker]}}
    )
    assert run(stack, timeout=150.0)
    assert stack.state is S.COMPLETED
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    assert sim.world.min_actor_distance > 2.0
    tr = probe.trace
    stopped = [t for t, v in zip(tr.t, tr.v, strict=True) if 8.0 < t < 35.0 and v < 0.05]
    assert stopped, "vehicle must stop for the pedestrian"
    assert 1 in tr.level  # prototype soft stop level
    assert "collision_warning" in events(stack)


def test_rtk_loss_uses_camera_fallback_and_recovers() -> None:
    window = {"start_s": 12.0, "end_s": 20.0, "quality": "rtk_float"}
    stack, probe = make_sim(
        {
            "route": {"default_destination": "khu_d"},
            "simulation": {"fix_quality_windows": [window]},
        }
    )
    assert run(stack, timeout=150.0)
    tr = probe.trace
    assert stack.state is S.COMPLETED
    assert S.DEGRADED in tr.states()
    assert "road_following" in tr.lateral
    degraded = [t for t, s in zip(tr.t, tr.state, strict=True) if s is S.DEGRADED]
    assert min(degraded) == pytest.approx(12.0, abs=0.2)
    assert max(degraded) == pytest.approx(23.0, abs=0.3)  # 3 s RTK recovery hold
    assert tr.max_abs_cte() < 1.5


def test_blocked_road_replans_then_emergency_stop() -> None:
    wall = [
        {"object_class": "vehicle", "lane_id": "T_A_BB", "x_m": 40.0, "y_m": float(d)}
        for d in range(-3, 7)
    ]
    stack, probe = make_sim(
        {
            "route": {"default_destination": "khu_d"},
            "simulation": {"obstacles": wall},
            "system": {"safety": {"max_replanning_s": 5.0}},
        }
    )
    assert run(stack, timeout=120.0)
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    assert stack.state is S.EMERGENCY_STOP
    assert S.REPLANNING in probe.trace.states()
    assert sim.world.min_actor_distance > 1.0
    assert sim.world.truth.v < 0.05


def test_gnss_dropout_safety_stop_and_resume() -> None:
    stack, probe = make_sim({"route": {"default_destination": "khu_d"}})
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    run(stack, timeout=15.0, until=lambda: stack.clock.now() > 10.0)
    sim.gnss.enabled = False
    run(stack, timeout=5.0, until=lambda: stack.clock.now() > 14.0)
    assert stack.state is S.SAFETY_STOP
    assert sim.world.truth.v < 1.0
    sim.gnss.enabled = True
    assert run(stack, timeout=150.0)
    assert stack.state is S.COMPLETED
    assert S.SAFETY_STOP in probe.trace.states()


def test_operator_pause_resume_and_estop() -> None:
    stack, probe = make_sim({"route": {"default_destination": "khu_d"}})
    run(stack, timeout=20.0, until=lambda: stack.clock.now() > 10.0)
    stack.command(CommandType.PAUSE)
    run(stack, timeout=10.0, until=lambda: stack.clock.now() > 16.0)
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    assert stack.state is S.PAUSED
    assert sim.world.truth.v == pytest.approx(0.0, abs=1e-6)
    stack.command(CommandType.RESUME)
    run(stack, timeout=10.0, until=lambda: stack.clock.now() > 20.0)
    assert stack.state is S.TRACKING
    stack.command(CommandType.EMERGENCY_STOP)
    run(stack, timeout=5.0, until=lambda: stack.clock.now() > 23.0)
    assert stack.state is S.EMERGENCY_STOP
    assert probe.trace.brake[-1]


def test_camera_failure_triggers_safety_stop() -> None:
    stack, _ = make_sim({"route": {"default_destination": "khu_d"}})
    sim = stack.sim
    assert isinstance(sim, SimHandles)
    run(stack, timeout=15.0, until=lambda: stack.clock.now() > 8.0)
    sim.perception.camera_ok = False
    run(stack, timeout=5.0, until=lambda: stack.clock.now() > 10.0)
    assert stack.state is S.SAFETY_STOP


def test_simulation_is_deterministic() -> None:
    def once() -> tuple[float, float, float]:
        stack, probe = make_sim(
            {
                "route": {"default_destination": "khu_d"},
                "simulation": {"gnss_position_noise_m": 0.05, "gnss_heading_noise_deg": 0.5},
            }
        )
        run(stack, timeout=30.0, until=lambda: stack.clock.now() > 25.0)
        return probe.trace.x[-1], probe.trace.y[-1], sum(probe.trace.cte[-50:])

    a, b = once(), once()
    assert a == b
    assert not any(math.isnan(v) for v in a)
