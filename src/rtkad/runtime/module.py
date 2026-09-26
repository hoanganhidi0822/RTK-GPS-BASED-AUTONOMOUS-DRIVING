"""Module lifecycle and health."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class Health(Enum):
    OK = "ok"
    DEGRADED = "degraded"  # recent step errors, still running
    FAILED = "failed"  # too many consecutive errors or a fatal error
    STOPPED = "stopped"


class Module(ABC):
    """A unit of periodic work (localization, planning, control, ...).

    Modules own their internal state exclusively, read inputs from the bus and publish
    immutable outputs. They contain no threading code; the executor calls :meth:`step`
    at the configured rate from exactly one thread.
    """

    name: str = "module"
    critical: bool = True  # a FAILED critical module forces an emergency stop

    def start(self) -> None:  # noqa: B027 - optional hook
        """Acquire resources (called once before the first step)."""

    @abstractmethod
    def step(self, now: float) -> None:
        """Run one cycle. ``now`` is the executor's clock time [s]."""

    def stop(self) -> None:  # noqa: B027 - optional hook
        """Release resources (called once, even after failures)."""


class Service(ABC):
    """A blocking loop in its own thread (hardware I/O, GPU inference).

    ``run`` must return promptly once ``stop_event`` is set; blocking calls must use
    timeouts no longer than ~0.2 s.
    """

    name: str = "service"
    critical: bool = True

    @abstractmethod
    def run(self, stop_event: threading.Event) -> None: ...

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources after the thread has stopped."""


@dataclass(frozen=True, slots=True)
class ModuleReport:
    name: str
    health: Health
    critical: bool
    consecutive_errors: int
    total_errors: int
    last_error: str | None


class HealthRegistry:
    """Thread-safe health of every module/service, published to the safety monitor."""

    def __init__(self) -> None:
        self._reports: dict[str, ModuleReport] = {}
        self._lock = threading.Lock()

    def update(self, report: ModuleReport) -> None:
        with self._lock:
            self._reports[report.name] = report

    def snapshot(self) -> dict[str, ModuleReport]:
        with self._lock:
            return dict(self._reports)

    def failed_critical(self) -> list[str]:
        return [
            r.name for r in self.snapshot().values() if r.critical and r.health is Health.FAILED
        ]
