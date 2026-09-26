"""GNSS serial reader thread."""

from __future__ import annotations

import threading
from typing import Any

from rtkad.common.clock import Clock
from rtkad.common.errors import DriverError
from rtkad.common.log import Throttle, get_logger
from rtkad.common.metrics import MetricsRegistry
from rtkad.config.schema import GnssConfig
from rtkad.drivers.gnss.nmea import GnssEpochAssembler
from rtkad.drivers.serial_port import Backoff, discover_ports, open_serial, serial_exceptions
from rtkad.msgs.localization import GnssFix
from rtkad.runtime.bus import BoundedQueue
from rtkad.runtime.module import Service

log = get_logger(__name__)


class GnssSerialService(Service):
    """Reads NMEA lines, assembles fixes and pushes them into the ``gnss/fix`` queue.

    Every received epoch is stamped with the monotonic clock at reception. Serial errors
    close the port and trigger a reconnection with exponential back-off; the control loop is
    never blocked (it detects missing fixes through the localization timeout instead).
    """

    name = "gnss_serial"

    def __init__(
        self,
        cfg: GnssConfig,
        out: BoundedQueue[GnssFix],
        clock: Clock,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.out = out
        self.clock = clock
        self.metrics = metrics or MetricsRegistry()
        self.assembler = GnssEpochAssembler()
        self._ser: Any = None
        self._throttle = Throttle(5.0)

    def _connect(self) -> None:
        port = self.cfg.port
        if port is None:
            port, _ = discover_ports(self.cfg.baudrate)
            if port is None:
                raise DriverError("no serial port streaming NMEA found")
        self._ser = open_serial(port, self.cfg.baudrate, self.cfg.read_timeout_s)
        log.info("GNSS connected on %s @ %d baud", port, self.cfg.baudrate)

    def _disconnect(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except (*serial_exceptions(),):
                log.debug("error while closing GNSS port", exc_info=True)
            self._ser = None

    def run(self, stop_event: threading.Event) -> None:
        backoff = Backoff(self.cfg.reconnect_backoff_min_s, self.cfg.reconnect_backoff_max_s)
        errors = serial_exceptions()
        while not stop_event.is_set():
            if self._ser is None:
                try:
                    self._connect()
                    backoff.reset()
                except DriverError as exc:
                    if self._throttle.ready("connect")[0]:
                        log.warning("GNSS unavailable: %s (retrying)", exc)
                    stop_event.wait(backoff.next())
                    continue
            try:
                raw = self._ser.readline()
            except errors as exc:
                log.error("GNSS read failed: %s; reconnecting", exc)
                self.metrics.increment("gnss.disconnects")
                self._disconnect()
                stop_event.wait(backoff.next())
                continue
            if not raw:
                continue
            fix = self.assembler.feed(raw.decode("ascii", errors="ignore"), self.clock.now())
            if fix is not None:
                self.metrics.rate("gnss.fix").tick()
                if not self.out.put(fix):
                    self.metrics.increment("gnss.dropped")
        self._disconnect()

    def close(self) -> None:
        self._disconnect()
