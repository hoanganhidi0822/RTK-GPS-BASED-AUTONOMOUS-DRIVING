from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from rtkad.common.clock import MonotonicClock
from rtkad.common.errors import RoutingFailure
from rtkad.common.frames import FrameId
from rtkad.config.schema import SafetyConfig
from rtkad.hmi.audio import AudioAnnouncer, LogPlayer
from rtkad.hmi.commands import parse_command
from rtkad.hmi.keyboard import KeyboardHmi
from rtkad.hmi.poi import PoiMonitor
from rtkad.hmi.voice import VoiceIntent, classify_destination
from rtkad.mapping.model import PointOfInterest
from rtkad.msgs.base import Header, frozen_array
from rtkad.msgs.control import ActuatorStatus
from rtkad.msgs.geometry import Accel2D, Pose2D, Twist2D
from rtkad.msgs.localization import FixQuality, LocalizationStatus, VehicleState
from rtkad.msgs.perception import PerceptionResult
from rtkad.msgs.planning import (
    BehaviorDecision,
    LateralSource,
    LongitudinalMode,
    PlannerDebugInfo,
    PlannerOutput,
    PlannerStatus,
)
from rtkad.msgs.routing import Route
from rtkad.msgs.system import Command, CommandType, Event, SafetyStatus, SystemState
from rtkad.runtime.bus import BoundedQueue, Topic
from rtkad.system.manager import ALLOWED, ManagerConfig, SystemManager
from rtkad.system.safety import SafetyMonitor

S = SystemState


def vs(
    t: float, status: LocalizationStatus = LocalizationStatus.OK, x: float = 0.0
) -> VehicleState:
    return VehicleState(
        Header(t, FrameId.MAP),
        Pose2D(x, 0.0, 0.0),
        Twist2D(),
        Accel2D(),
        status,
        FixQuality.RTK_FIXED,
        0.0,
        0.0,
    )


def perception(t: float, ok: bool = True) -> PerceptionResult:
    return PerceptionResult(Header(t, FrameId.BASE_LINK), 1, (), t, None, None, ok)


def actuator(t: float, connected: bool = True) -> ActuatorStatus:
    return ActuatorStatus(Header(t, FrameId.BASE_LINK), connected, "x", 0, 0)


# --------------------------------------------------------------------------- safety monitor


def test_rtk_fallback_hysteresis() -> None:
    mon = SafetyMonitor(SafetyConfig(rtk_recover_hold_s=3.0))
    ok = mon.evaluate(0.0, vs(0.0), perception(0.0), actuator(0.0), [])
    assert ok.localization_ok
    assert not ok.use_road_following
    assert not ok.must_stop
    lost = mon.evaluate(
        1.0, vs(1.0, LocalizationStatus.DEGRADED), perception(1.0), actuator(1.0), []
    )
    assert lost.use_road_following  # immediately (prototype seg_mode)
    assert lost.localization_available
    assert not lost.must_stop
    assert mon.evaluate(2.0, vs(2.0), perception(2.0), actuator(2.0), []).use_road_following
    assert mon.evaluate(4.5, vs(4.5), perception(4.5), actuator(4.5), []).use_road_following
    # dip -> the 3 s hold restarts
    mon.evaluate(4.6, vs(4.6, LocalizationStatus.DEGRADED), perception(4.6), actuator(4.6), [])
    assert mon.evaluate(7.0, vs(7.0), perception(7.0), actuator(7.0), []).use_road_following
    assert not mon.evaluate(10.1, vs(10.1), perception(10.1), actuator(10.1), []).use_road_following


def test_safety_faults() -> None:
    mon = SafetyMonitor(SafetyConfig())
    stale = mon.evaluate(5.0, vs(1.0), perception(5.0), actuator(5.0), [])
    assert stale.must_stop
    assert "GNSS: no fresh fix" in stale.faults
    cam = mon.evaluate(5.0, vs(5.0), perception(3.0), actuator(5.0), [])
    assert not cam.perception_ok
    assert cam.must_stop
    act = mon.evaluate(5.0, vs(5.0), perception(5.0), actuator(5.0, connected=False), ["planning"])
    assert not act.actuator_ok
    assert "module planning failed" in act.faults
    no_fallback = SafetyMonitor(SafetyConfig(road_following_fallback=False)).evaluate(
        5.0, vs(5.0, LocalizationStatus.DEGRADED), perception(5.0), actuator(5.0), []
    )
    assert no_fallback.must_stop


# --------------------------------------------------------------------------- state machine


class FakeRoutes:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def plan(self, vehicle: VehicleState, destination: str, now: float) -> Route:
        if self.fail:
            raise RoutingFailure("no lane")
        pts = frozen_array(np.column_stack((np.linspace(0, 50, 11), np.zeros(11))))
        return Route(Header(now, FrameId.MAP), destination, (), pts)


def safe(t: float, road: bool = False, stop: bool = False) -> SafetyStatus:
    return SafetyStatus(
        Header(t, FrameId.MAP), not road, not stop, road, True, True, ("fault",) if stop else ()
    )


def planner(
    status: PlannerStatus = PlannerStatus.OK,
    goal: bool = False,
    mode: LongitudinalMode = LongitudinalMode.CRUISE,
) -> PlannerOutput:
    return PlannerOutput(
        Header(0.0, FrameId.MAP),
        status,
        None,
        BehaviorDecision(mode, LateralSource.TRAJECTORY, 2.5, goal_reached=goal),
        PlannerDebugInfo(),
    )


class Harness:
    def __init__(self, cfg: ManagerConfig | None = None, routes: FakeRoutes | None = None) -> None:
        self.routes_published: list[Route] = []
        self.events: list[Event] = []
        self.shutdown = False
        self.m = SystemManager(
            cfg or ManagerConfig(),
            routes or FakeRoutes(),
            self.routes_published.append,
            self.events.append,
            lambda: setattr(self, "shutdown", True),
        )
        self.t = 0.0

    def tick(
        self,
        *cmds: Command,
        safety: SafetyStatus | None = None,
        plan: PlannerOutput | None = None,
        failed: list[str] | None = None,
    ) -> SystemState:
        self.t += 0.1
        status = self.m.update(
            self.t, list(cmds), vs(self.t), safety or safe(self.t), plan, failed or []
        )
        return status.state

    def cmd(self, t: CommandType, **kw: str) -> Command:
        return Command(t, self.t, "test", **kw)


def test_nominal_mission_flow() -> None:
    h = Harness()
    assert h.tick() is S.IDLE
    assert h.tick(h.cmd(CommandType.SET_DESTINATION, destination="khu_d")) is S.TRACKING
    assert len(h.routes_published) == 1
    assert h.tick(plan=planner()) is S.TRACKING
    assert h.tick(plan=planner(goal=True)) is S.COMPLETED
    names = [e.name for e in h.events]
    assert "route_ready" in names
    assert "destination_reached" in names


def test_manual_engage_and_operator_commands() -> None:
    h = Harness(ManagerConfig(auto_engage=False))
    h.tick()
    assert h.tick(h.cmd(CommandType.SET_DESTINATION, destination="go")) is S.READY
    assert h.tick(h.cmd(CommandType.START_AUTONOMOUS)) is S.TRACKING
    assert h.tick(h.cmd(CommandType.PAUSE)) is S.PAUSED
    assert h.tick(h.cmd(CommandType.RESUME)) is S.TRACKING
    assert h.tick(h.cmd(CommandType.STOP_AUTONOMOUS)) is S.READY
    assert h.tick(h.cmd(CommandType.RESUME)) is S.READY  # ignored in READY
    assert h.tick(h.cmd(CommandType.EMERGENCY_STOP)) is S.EMERGENCY_STOP
    assert h.tick(h.cmd(CommandType.START_AUTONOMOUS)) is S.EMERGENCY_STOP  # latched
    assert h.tick(h.cmd(CommandType.RESET_EMERGENCY)) is S.READY
    h.tick(h.cmd(CommandType.SET_PARKING_TARGET, parking_slot="P1"))
    assert "not supported" in h.m.message
    h.tick(h.cmd(CommandType.SHUTDOWN))
    assert h.shutdown


def test_engage_refused_when_unsafe() -> None:
    h = Harness(ManagerConfig(auto_engage=False))
    h.tick()
    h.tick(h.cmd(CommandType.SET_DESTINATION, destination="go"))
    assert h.tick(h.cmd(CommandType.START_AUTONOMOUS), safety=safe(h.t, stop=True)) is S.READY
    assert "Cannot engage" in h.m.message


def test_routing_failure_returns_to_idle() -> None:
    h = Harness(routes=FakeRoutes(fail=True))
    h.tick()
    assert h.tick(h.cmd(CommandType.SET_DESTINATION, destination="moon")) is S.IDLE
    assert h.events[-1].name == "state_changed"
    assert any(e.name == "routing_failed" for e in h.events)


def test_degraded_safety_stop_and_replanning() -> None:
    h = Harness(ManagerConfig(max_replanning_s=1.0))
    h.tick()
    h.tick(h.cmd(CommandType.SET_DESTINATION, destination="go"))
    assert h.tick(safety=safe(h.t, road=True)) is S.DEGRADED
    assert h.tick() is S.TRACKING
    assert h.tick(safety=safe(h.t, stop=True)) is S.SAFETY_STOP
    assert h.tick() is S.TRACKING  # auto-resume once cleared
    assert h.tick(plan=planner(PlannerStatus.NO_FEASIBLE_CANDIDATE)) is S.REPLANNING
    assert h.tick(plan=planner(PlannerStatus.OK)) is S.TRACKING
    h.tick(plan=planner(PlannerStatus.NO_FEASIBLE_CANDIDATE))
    for _ in range(12):
        state = h.tick(plan=planner(PlannerStatus.NO_FEASIBLE_CANDIDATE))
    assert state is S.EMERGENCY_STOP


def test_collision_warning_event_once_per_stop() -> None:
    h = Harness()
    h.tick()
    h.tick(h.cmd(CommandType.SET_DESTINATION, destination="go"))
    for _ in range(3):
        h.tick(plan=planner(mode=LongitudinalMode.YIELD_STOP))
    assert [e.name for e in h.events].count("collision_warning") == 1


def test_failed_module_is_terminal() -> None:
    h = Harness()
    h.tick()
    assert h.tick(failed=["planning"]) is S.FAILED
    assert h.tick(h.cmd(CommandType.RESET_EMERGENCY)) is S.FAILED
    assert ALLOWED[S.FAILED] == frozenset()


def test_every_state_is_reachable() -> None:
    reachable = {S.INITIALIZING}
    frontier = [S.INITIALIZING]
    while frontier:
        s = frontier.pop()
        for t in ALLOWED[s]:
            if t not in reachable:
                reachable.add(t)
                frontier.append(t)
    assert reachable == set(SystemState)


# --------------------------------------------------------------------------- hmi


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("start", CommandType.START_AUTONOMOUS),
        ("goto khu_d", CommandType.SET_DESTINATION),
        ("mode manual", CommandType.CHANGE_MODE),
        ("estop", CommandType.EMERGENCY_STOP),
        ("park P3", CommandType.SET_PARKING_TARGET),
    ],
)
def test_parse_command(text: str, expected: CommandType) -> None:
    cmd = parse_command(text, "test", 1.0)
    assert cmd is not None
    assert cmd.type is expected


def test_parse_command_rejects_garbage() -> None:
    assert parse_command("", "t", 0.0) is None
    assert parse_command("fly away", "t", 0.0) is None
    assert parse_command("mode turbo", "t", 0.0) is None


def test_voice_intent() -> None:
    assert classify_destination("Cho tôi đến Khu D nhé") == "khu_d"
    assert classify_destination("xưởng gỗ ở đâu") == "go"
    intent = VoiceIntent({"khu_d", "go"}, backend=lambda text, dests: "rm -rf /")
    assert intent.to_command("hát một bài đi", 0.0) is None  # LLM output not whitelisted
    cmd = intent.to_command("đi khu dê", 0.0)
    assert cmd is not None
    assert cmd.destination == "khu_d"


def test_keyboard_hmi_reads_commands() -> None:
    r, w = os.pipe()
    out: BoundedQueue[Command] = BoundedQueue("cmd", 8)
    with os.fdopen(r) as reader, os.fdopen(w, "w") as writer:
        hmi = KeyboardHmi(out, MonotonicClock(), stream=reader)
        stop = threading.Event()
        t = threading.Thread(target=hmi.run, args=(stop,))
        t.start()
        writer.write("goto go\nnonsense\nstart\n")
        writer.flush()
        got = [out.get(timeout=2.0), out.get(timeout=2.0)]
        stop.set()
        t.join(2.0)
    assert [c.type for c in got if c] == [CommandType.SET_DESTINATION, CommandType.START_AUTONOMOUS]


def test_audio_announcer_maps_events(tmp_path: Path) -> None:
    wav = tmp_path / "warn.wav"
    wav.write_bytes(b"RIFF")
    poi_wav = tmp_path / "khu_c.wav"
    poi_wav.write_bytes(b"RIFF")
    player = LogPlayer()
    ann = AudioAnnouncer(
        BoundedQueue("ev", 4), {"collision_warning": wav}, {"khu_c": poi_wav}, player
    )
    ann.handle(Event(0.0, "collision_warning"))
    ann.handle(Event(0.0, "poi_entered", "khu_c"))
    ann.handle(Event(0.0, "state_changed", "x"))
    ann.handle(Event(0.0, "poi_entered", "unknown"))
    assert player.played == [wav, poi_wav]


def test_poi_monitor_announces_once() -> None:
    vehicle: Topic[VehicleState] = Topic("v")
    system: Topic = Topic("s")
    events: list[Event] = []
    mon = PoiMonitor(
        (PointOfInterest("khu_c", "Khu C", 10.0, 0.0, 5.0),), vehicle, system, events.append
    )
    for i, x in enumerate([0.0, 8.0, 9.0, 20.0, 11.0]):
        vehicle.publish(vs(float(i), x=x))
        mon.step(float(i))
    assert [e.detail for e in events] == ["khu_c", "khu_c"]
