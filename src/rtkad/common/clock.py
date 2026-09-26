"""Time sources.

All message stamps are *monotonic* seconds (``float``) obtained from a :class:`Clock`.
Production code never calls :func:`time.time` / :func:`time.monotonic` directly so that the
whole stack can run on a simulated clock (deterministic tests, replay).
"""

from __future__ import annotations

import threading
import time
from typing import Protocol


class Clock(Protocol):
    """A source of monotonic time in seconds."""

    def now(self) -> float: ...

    def sleep_until(self, deadline: float, stop_event: threading.Event | None = None) -> bool:
        """Block until ``deadline``. Returns ``False`` if ``stop_event`` was set first."""
        ...


class MonotonicClock:
    """Real-time clock based on :func:`time.monotonic`."""

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, deadline: float, stop_event: threading.Event | None = None) -> bool:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return not (stop_event is not None and stop_event.is_set())
        if stop_event is None:
            time.sleep(remaining)
            return True
        return not stop_event.wait(remaining)


class SimClock:
    """Manually advanced clock for simulation and deterministic tests.

    ``sleep_until`` advances the clock instead of blocking, so a single-threaded executor
    driven by a :class:`SimClock` runs as fast as the CPU allows and is fully reproducible.
    """

    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._t

    def advance(self, dt: float) -> float:
        if dt < 0.0:
            raise ValueError("SimClock cannot go backwards")
        with self._lock:
            self._t += dt
            return self._t

    def set(self, t: float) -> None:
        with self._lock:
            if t < self._t:
                raise ValueError("SimClock cannot go backwards")
            self._t = t

    def sleep_until(self, deadline: float, stop_event: threading.Event | None = None) -> bool:
        if stop_event is not None and stop_event.is_set():
            return False
        with self._lock:
            self._t = max(self._t, deadline)
        return True
