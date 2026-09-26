from __future__ import annotations

import threading
import time

from rtkad.common.clock import MonotonicClock
from rtkad.common.frames import FrameId
from rtkad.config.schema import ActuatorConfig
from rtkad.drivers.stm32 import DryRunActuator, Stm32Service, decode_frame
from rtkad.msgs.base import Header
from rtkad.msgs.control import ActuatorCommand, ActuatorStatus
from rtkad.runtime.bus import Topic


class RecordingSerial:
    def __init__(self, fail_after: int | None = None) -> None:
        self.frames: list[str] = []
        self.fail_after = fail_after
        self.closed = False

    def write(self, data: bytes) -> int:
        if self.fail_after is not None and len(self.frames) >= self.fail_after:
            raise OSError("usb reset")
        self.frames.append(data.decode("ascii"))
        return len(data)

    def close(self) -> None:
        self.closed = True


def _run(service: Stm32Service, seconds: float) -> None:
    stop = threading.Event()
    t = threading.Thread(target=service.run, args=(stop,))
    t.start()
    time.sleep(seconds)
    stop.set()
    t.join(2.0)
    assert not t.is_alive()


def test_service_sends_commands_and_watchdog_brakes() -> None:
    clock = MonotonicClock()
    commands: Topic[ActuatorCommand] = Topic("cmd")
    status: Topic[ActuatorStatus] = Topic("status")
    ser = RecordingSerial()
    cfg = ActuatorConfig(port="/dev/fake", send_rate_hz=100.0, command_timeout_s=0.1)
    svc = Stm32Service(cfg, commands, status, clock, opener=lambda *a: ser)
    commands.publish(ActuatorCommand(Header(clock.now(), FrameId.BASE_LINK), -5, 9, False))
    _run(svc, 0.3)
    decoded = [decode_frame(f) for f in ser.frames]
    assert decoded[0] == (-5, 9, False)
    assert decoded[-1] == (-5, 0, True)  # command went stale -> braking stop, wheel kept
    last = status.latest()
    assert last is not None
    assert last.connected
    assert last.frames_sent == len(ser.frames)


def test_service_reconnects_after_write_error() -> None:
    clock = MonotonicClock()
    commands: Topic[ActuatorCommand] = Topic("cmd")
    status: Topic[ActuatorStatus] = Topic("status")
    opened: list[RecordingSerial] = []

    def opener(*_: object) -> RecordingSerial:
        s = RecordingSerial(fail_after=2)
        opened.append(s)
        return s

    cfg = ActuatorConfig(
        port="/dev/fake",
        send_rate_hz=200.0,
        reconnect_backoff_min_s=0.01,
        reconnect_backoff_max_s=0.02,
    )
    svc = Stm32Service(cfg, commands, status, clock, opener=opener)
    _run(svc, 0.2)
    assert len(opened) >= 2
    assert svc.write_errors >= 1
    assert opened[0].closed
    # before any command the board receives neutral, brake-released frames
    assert decode_frame(opened[0].frames[0]) == (0, 0, False)


def test_dry_run_actuator_records_frames() -> None:
    commands: Topic[ActuatorCommand] = Topic("cmd")
    status: Topic[ActuatorStatus] = Topic("status")
    dry = DryRunActuator(commands, status)
    dry.step(0.0)
    commands.publish(ActuatorCommand(Header(0.1, FrameId.BASE_LINK), 12, 4, False))
    dry.step(0.1)
    assert dry.frames == ["0120040"]
    st = status.latest()
    assert st is not None
    assert st.frames_sent == 1
