"""STM32 steering / throttle / brake board.

Protocol (unchanged from the prototype, ASCII, 115200 baud, no delimiter or checksum)::

    AAA SSS B     e.g. "1050090" = 5 deg LEFT, level 9, brake released
    AAA  steering [deg]: 0..35 = right, 100 + |angle| = left
    SSS  speed level 0..10
    B    brake 0/1

:func:`encode_frame` accepts integers only and validates ranges, so a malformed frame can no
longer be produced (the prototype sent a float angle at the goal). :class:`Stm32Service`
runs in its own thread, re-sends the latest command at a fixed rate (heartbeat) and falls
back to a braking stop frame when the controller stops publishing (watchdog).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from rtkad.common.clock import Clock
from rtkad.common.errors import DriverError, ProtocolError
from rtkad.common.frames import FrameId
from rtkad.common.log import Throttle, get_logger
from rtkad.config.schema import ActuatorConfig
from rtkad.drivers.serial_port import Backoff, discover_ports, open_serial, serial_exceptions
from rtkad.msgs.base import Header
from rtkad.msgs.control import ActuatorCommand, ActuatorStatus
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Module, Service

log = get_logger(__name__)

FRAME_LENGTH = 7
LEFT_OFFSET = 100


def encode_frame(steer_deg: int, speed_level: int, brake: bool) -> str:
    """Encode one command frame. ``steer_deg`` positive = RIGHT."""
    if not isinstance(steer_deg, int) or isinstance(steer_deg, bool):
        raise ProtocolError(f"steering must be an int, got {steer_deg!r}")
    if not isinstance(speed_level, int) or isinstance(speed_level, bool):
        raise ProtocolError(f"speed level must be an int, got {speed_level!r}")
    if not -35 <= steer_deg <= 35:
        raise ProtocolError(f"steering {steer_deg} outside [-35, 35]")
    if not 0 <= speed_level <= 10:
        raise ProtocolError(f"speed level {speed_level} outside [0, 10]")
    angle = LEFT_OFFSET + abs(steer_deg) if steer_deg < 0 else steer_deg
    frame = f"{angle:03d}{speed_level:03d}{int(bool(brake)):01d}"
    assert len(frame) == FRAME_LENGTH
    return frame


def decode_frame(frame: str) -> tuple[int, int, bool]:
    """Inverse of :func:`encode_frame` (used by tests and the dry-run actuator)."""
    if len(frame) != FRAME_LENGTH or not frame.isdigit():
        raise ProtocolError(f"malformed frame {frame!r}")
    angle, level, brake = int(frame[:3]), int(frame[3:6]), frame[6] == "1"
    steer = -(angle - LEFT_OFFSET) if angle >= LEFT_OFFSET else angle
    return steer, level, brake


def command_frame(cmd: ActuatorCommand) -> str:
    return encode_frame(cmd.steer_deg, cmd.speed_level, cmd.brake)


class Stm32Service(Service):
    name = "stm32"

    def __init__(
        self,
        cfg: ActuatorConfig,
        commands: Topic[ActuatorCommand],
        status_out: Topic[ActuatorStatus],
        clock: Clock,
        opener: Callable[[str, int, float, float | None], Any] = open_serial,
    ) -> None:
        self.cfg = cfg
        self.commands = commands
        self.status_out = status_out
        self.clock = clock
        self.opener = opener
        self._ser: Any = None
        self._port: str | None = None
        self.frames_sent = 0
        self.write_errors = 0
        self._last_error: str | None = None
        self._throttle = Throttle(5.0)
        self._last_steer = 0

    def _connect(self) -> None:
        port = self.cfg.port
        if port is None:
            _, port = discover_ports(self.cfg.baudrate)
            if port is None:
                raise DriverError("no non-NMEA serial port found for the STM32 board")
        self._ser = self.opener(port, self.cfg.baudrate, 0.1, self.cfg.write_timeout_s)
        self._port = port
        log.info("STM32 connected on %s", port)

    def _disconnect(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except (*serial_exceptions(),):
                log.debug("error closing STM32 port", exc_info=True)
        self._ser = None

    def _select(self, now: float) -> ActuatorCommand:
        cmd = self.commands.latest()
        if cmd is not None and now - cmd.header.stamp <= self.cfg.command_timeout_s:
            self._last_steer = cmd.steer_deg
            return cmd
        if cmd is not None and self._throttle.ready("stale")[0]:
            log.error("no fresh command for %.2fs: sending braking stop", now - cmd.header.stamp)
        # watchdog: keep the wheel where it is, throttle 0, brake (none before first command)
        return ActuatorCommand(Header(now, FrameId.BASE_LINK), self._last_steer, 0, cmd is not None)

    def _publish_status(self, now: float, last: ActuatorCommand | None) -> None:
        self.status_out.publish(
            ActuatorStatus(
                Header(now, FrameId.BASE_LINK),
                self._ser is not None,
                self._port,
                self.frames_sent,
                self.write_errors,
                self._last_error,
                last,
            )
        )

    def run(self, stop_event: threading.Event) -> None:
        backoff = Backoff(self.cfg.reconnect_backoff_min_s, self.cfg.reconnect_backoff_max_s)
        period = 1.0 / self.cfg.send_rate_hz
        errors: tuple[type[BaseException], ...] = (*serial_exceptions(), DriverError)
        while not stop_event.is_set():
            now = self.clock.now()
            if self._ser is None:
                try:
                    self._connect()
                    backoff.reset()
                except errors as exc:
                    self._last_error = str(exc)
                    if self._throttle.ready("connect")[0]:
                        log.error("STM32 unavailable: %s (retrying)", exc)
                    self._publish_status(now, None)
                    stop_event.wait(backoff.next())
                    continue
            cmd = self._select(now)
            try:
                self._ser.write(command_frame(cmd).encode("ascii"))
                self.frames_sent += 1
            except errors as exc:
                self.write_errors += 1
                self._last_error = str(exc)
                log.error("STM32 write failed: %s; reconnecting", exc)
                self._disconnect()
            self._publish_status(now, cmd)
            stop_event.wait(period)
        self._disconnect()

    def close(self) -> None:
        self._disconnect()


class DryRunActuator(Module):
    """Actuator stand-in for replay: validates and records frames, reports 'connected'."""

    name = "actuator_dry_run"
    critical = False

    def __init__(self, commands: Topic[ActuatorCommand], status_out: Topic[ActuatorStatus]) -> None:
        self.commands = commands
        self.status_out = status_out
        self.frames: list[str] = []

    def step(self, now: float) -> None:
        cmd = self.commands.latest()
        if cmd is not None:
            self.frames.append(command_frame(cmd))
        self.status_out.publish(
            ActuatorStatus(
                Header(now, FrameId.BASE_LINK), True, "dry-run", len(self.frames), 0, None, cmd
            )
        )
