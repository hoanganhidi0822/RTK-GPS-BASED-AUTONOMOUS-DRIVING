"""Runtime metrics: latencies, rates, counters and gauges.

Metrics are cheap (O(1) per sample, bounded memory) and thread-safe. The executor records
per-module step latency and deadline overruns; modules record domain metrics such as
inference latency or number of planner candidates. A snapshot is logged periodically and
exposed to the debug viewer.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StatSummary:
    count: int
    last: float
    mean: float
    p50: float
    p95: float
    max: float


class RollingStat:
    """Statistics over the last ``window`` samples."""

    def __init__(self, window: int = 200) -> None:
        self._samples: deque[float] = deque(maxlen=window)
        self._count = 0
        self._lock = threading.Lock()

    def add(self, value: float) -> None:
        with self._lock:
            self._samples.append(value)
            self._count += 1

    def summary(self) -> StatSummary | None:
        with self._lock:
            if not self._samples:
                return None
            data = sorted(self._samples)
            last = self._samples[-1]
            count = self._count
        n = len(data)

        def pct(p: float) -> float:
            return data[min(n - 1, max(0, math.ceil(p * n) - 1))]

        return StatSummary(count, last, sum(data) / n, pct(0.5), pct(0.95), data[-1])


class RateMeter:
    """Event rate [Hz] over a sliding time window."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def tick(self, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._stamps.append(t)
            self._trim(t)

    def _trim(self, now: float) -> None:
        while self._stamps and now - self._stamps[0] > self.window_s:
            self._stamps.popleft()

    def rate(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._trim(t)
            n = len(self._stamps)
            if n < 2:
                return 0.0
            span = self._stamps[-1] - self._stamps[0]
            return (n - 1) / span if span > 0.0 else 0.0


class MetricsRegistry:
    """Named metrics shared by the whole process."""

    def __init__(self) -> None:
        self._stats: dict[str, RollingStat] = {}
        self._rates: dict[str, RateMeter] = {}
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._lock = threading.Lock()

    def stat(self, name: str) -> RollingStat:
        with self._lock:
            if name not in self._stats:
                self._stats[name] = RollingStat()
            return self._stats[name]

    def observe(self, name: str, value: float) -> None:
        self.stat(name).add(value)

    def rate(self, name: str) -> RateMeter:
        with self._lock:
            if name not in self._rates:
                self._rates[name] = RateMeter()
            return self._rates[name]

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def gauges(self) -> dict[str, float]:
        with self._lock:
            return dict(self._gauges)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            stats = dict(self._stats)
            rates = dict(self._rates)
        return {
            "stats": {k: v.summary() for k, v in stats.items()},
            "rates": {k: v.rate() for k, v in rates.items()},
            "counters": self.counters(),
            "gauges": self.gauges(),
        }

    def format_summary(self) -> str:
        """One-line summary: mean/p95 of every statistic and rates [Hz].

        Statistics are durations in seconds (printed in ms) unless their name ends with a
        unit suffix (``_m``, ``_mps``, ``_rad``), in which case they are printed as is.
        """
        snap = self.snapshot()
        parts: list[str] = []
        stats = snap["stats"]
        assert isinstance(stats, dict)
        for name in sorted(stats):
            s = stats[name]
            if s is None:
                continue
            if name.endswith(("_m", "_mps", "_rad")):
                parts.append(f"{name}={s.mean:.3f}/{s.p95:.3f}")
            else:
                parts.append(f"{name}={s.mean * 1e3:.1f}/{s.p95 * 1e3:.1f}ms")
        rates = snap["rates"]
        assert isinstance(rates, dict)
        for name in sorted(rates):
            parts.append(f"{name}={rates[name]:.1f}Hz")
        return " ".join(parts)


class CpuMeter:
    """Process CPU usage [% of one core] between successive calls (no psutil needed)."""

    def __init__(self) -> None:
        self._wall = time.monotonic()
        self._cpu = time.process_time()

    def sample(self) -> float:
        wall, cpu = time.monotonic(), time.process_time()
        dw, dc = wall - self._wall, cpu - self._cpu
        self._wall, self._cpu = wall, cpu
        return 100.0 * dc / dw if dw > 0.0 else 0.0
