"""Serial port helpers shared by the GNSS and STM32 drivers (pyserial imported lazily)."""

from __future__ import annotations

from typing import Any

from rtkad.common.errors import DriverError


def _serial() -> Any:
    try:
        import serial
        import serial.tools.list_ports
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DriverError("pyserial is not installed (pip install rtkad[hw])") from exc
    return serial


def open_serial(
    port: str, baudrate: int, timeout: float, write_timeout: float | None = None
) -> Any:
    serial = _serial()
    try:
        return serial.Serial(port, baudrate=baudrate, timeout=timeout, write_timeout=write_timeout)
    except (serial.SerialException, OSError) as exc:
        raise DriverError(f"cannot open {port}: {exc}") from exc


def serial_exceptions() -> tuple[type[BaseException], ...]:
    serial = _serial()
    return (serial.SerialException, OSError)


def list_usb_serial_ports() -> list[str]:
    serial = _serial()
    return sorted(p.device for p in serial.tools.list_ports.comports() if "ttyUSB" in p.device)


def probe_nmea(port: str, baudrate: int, lines: int = 5, timeout: float = 0.3) -> bool:
    """True if ``port`` streams NMEA sentences (used for GNSS/STM32 auto-detection)."""
    errors: tuple[type[BaseException], ...] = (DriverError, *serial_exceptions())
    try:
        with open_serial(port, baudrate, timeout) as ser:
            for _ in range(lines):
                if ser.readline().decode("ascii", errors="ignore").startswith("$G"):
                    return True
    except errors:
        return False
    return False


def discover_ports(baudrate: int) -> tuple[str | None, str | None]:
    """``(gnss_port, other_port)``: the first NMEA-streaming ttyUSB and the first other one."""
    ports = list_usb_serial_ports()
    gnss = next((p for p in ports if probe_nmea(p, baudrate)), None)
    other = next((p for p in ports if p != gnss), None)
    return gnss, other


class Backoff:
    """Exponential back-off between reconnection attempts."""

    def __init__(self, minimum: float, maximum: float) -> None:
        self.minimum = minimum
        self.maximum = maximum
        self._next = minimum

    def next(self) -> float:
        delay = self._next
        self._next = min(self.maximum, self._next * 2.0)
        return delay

    def reset(self) -> None:
        self._next = self.minimum
