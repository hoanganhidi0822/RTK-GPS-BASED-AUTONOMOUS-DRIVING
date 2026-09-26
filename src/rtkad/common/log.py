"""Unified logging.

* One configuration entry point: :func:`setup_logging`.
* Every record carries context fields: wall time, level, logger (module), thread, executor
  cycle and the current system state. The executor updates the per-thread cycle counter and
  the system manager publishes the system state, so a log line can always be correlated with
  the control cycle that produced it.
* Optional JSON-lines file output for offline analysis.
* :class:`Throttle` provides rate-limited logging for messages emitted every cycle.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

_context = threading.local()


class _SharedState:
    """Process-wide logging context shared by all threads."""

    lock = threading.Lock()
    system_state = "UNKNOWN"


LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d %(levelname)-7s [%(threadName)s] %(name)s "
    "(cycle=%(cycle)s state=%(sys_state)s): %(message)s"
)
DATE_FORMAT = "%H:%M:%S"


def set_cycle(cycle: int) -> None:
    """Record the executor cycle number of the calling thread (shown in every log line)."""
    _context.cycle = cycle


def get_cycle() -> int | None:
    return getattr(_context, "cycle", None)


def set_system_state(state: str) -> None:
    """Record the current system state (shown in every log line of every thread)."""
    with _SharedState.lock:
        _SharedState.system_state = state


def get_system_state() -> str:
    with _SharedState.lock:
        return _SharedState.system_state


class ContextFilter(logging.Filter):
    """Injects ``cycle`` and ``sys_state`` into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        cycle = get_cycle()
        record.cycle = "-" if cycle is None else cycle
        record.sys_state = get_system_state()
        return True


class JsonLinesFormatter(logging.Formatter):
    """Machine-readable log records (one JSON object per line)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "t": record.created,
            "level": record.levelname,
            "logger": record.name,
            "thread": record.threadName,
            "cycle": getattr(record, "cycle", None),
            "state": getattr(record, "sys_state", None),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    level: str = "INFO",
    *,
    json_file: str | Path | None = None,
    stream: Any = None,
) -> None:
    """Configure the root ``rtkad`` logger (idempotent)."""
    root = logging.getLogger("rtkad")
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    context = ContextFilter()
    console = logging.StreamHandler(stream if stream is not None else sys.stderr)
    console.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    console.addFilter(context)
    root.addHandler(console)
    if json_file is not None:
        path = Path(json_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(JsonLinesFormatter())
        fh.addFilter(context)
        root.addHandler(fh)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Logger below the ``rtkad`` hierarchy (``name`` is usually ``__name__``)."""
    if not name.startswith("rtkad"):
        name = f"rtkad.{name}"
    logger = logging.getLogger(name)
    if not any(isinstance(f, ContextFilter) for f in logger.filters):
        logger.addFilter(ContextFilter())
    return logger


class Throttle:
    """Allow an event at most once per ``period`` seconds per key (thread-safe)."""

    def __init__(self, period: float) -> None:
        self.period = period
        self._last: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self._lock = threading.Lock()

    def ready(self, key: str = "") -> tuple[bool, int]:
        """Return ``(allowed, suppressed_count_since_last_allowed)``."""
        now = time.monotonic()
        with self._lock:
            last = self._last.get(key)
            if last is None or now - last >= self.period:
                self._last[key] = now
                return True, self._suppressed.pop(key, 0)
            self._suppressed[key] = self._suppressed.get(key, 0) + 1
            return False, 0
