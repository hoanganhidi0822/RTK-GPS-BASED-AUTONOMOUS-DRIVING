from __future__ import annotations

import io
import logging

import numpy as np
import pytest

from rtkad.common.clock import SimClock
from rtkad.common.frames import FrameId
from rtkad.common.log import Throttle, get_logger, set_cycle, set_system_state, setup_logging
from rtkad.common.metrics import MetricsRegistry, RateMeter, RollingStat
from rtkad.msgs.base import Header, frozen_array
from rtkad.msgs.planning import Trajectory


def test_rolling_stat_percentiles() -> None:
    stat = RollingStat(window=100)
    for v in range(1, 101):
        stat.add(float(v))
    s = stat.summary()
    assert s is not None
    assert (s.count, s.p50, s.p95, s.max, s.mean) == (100, 50.0, 95.0, 100.0, 50.5)


def test_rate_meter() -> None:
    meter = RateMeter(window_s=2.0)
    for i in range(11):
        meter.tick(now=i * 0.1)
    assert meter.rate(now=1.0) == pytest.approx(10.0)


def test_metrics_summary_format() -> None:
    reg = MetricsRegistry()
    reg.observe("planning", 0.02)
    reg.increment("drops")
    assert "planning=20.0/20.0ms" in reg.format_summary()
    assert reg.counters() == {"drops": 1}


def test_log_lines_carry_cycle_and_state() -> None:
    stream = io.StringIO()
    setup_logging("DEBUG", stream=stream)
    set_cycle(42)
    set_system_state("TRACKING")
    get_logger("unit").info("hello")
    line = stream.getvalue()
    assert "cycle=42 state=TRACKING" in line
    assert "rtkad.unit" in line
    setup_logging("INFO", stream=io.StringIO())
    logging.getLogger("rtkad").handlers.clear()


def test_throttle() -> None:
    thr = Throttle(period=100.0)
    assert thr.ready("a") == (True, 0)
    assert thr.ready("a") == (False, 0)
    assert thr.ready("b")[0]


def test_sim_clock_never_goes_backwards() -> None:
    clock = SimClock(1.0)
    assert clock.sleep_until(2.5)
    assert clock.now() == 2.5
    with pytest.raises(ValueError, match="backwards"):
        clock.set(1.0)


def test_frozen_arrays_are_read_only() -> None:
    arr = frozen_array([1.0, 2.0])
    with pytest.raises(ValueError, match="read-only"):
        arr[0] = 3.0


def test_trajectory_rejects_inconsistent_lengths() -> None:
    z = np.zeros(3)
    with pytest.raises(ValueError, match="yaw"):
        Trajectory.from_arrays(
            Header(0.0, FrameId.MAP), x=z, y=z, yaw=np.zeros(2), s=z, v=z, a=z, kappa=z, t=z
        )
