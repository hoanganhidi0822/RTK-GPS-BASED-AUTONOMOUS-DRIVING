from __future__ import annotations

import threading
import time

import pytest

from rtkad.common.clock import MonotonicClock, SimClock
from rtkad.common.errors import ConfigError
from rtkad.runtime.bus import BoundedQueue, MessageBus, OverflowPolicy, Topic, TopicKey
from rtkad.runtime.executor import SequentialExecutor, ThreadedExecutor
from rtkad.runtime.module import Health, Module, Service


def test_topic_latest_value_and_sequence() -> None:
    topic: Topic[int] = Topic("t")
    assert topic.latest_with_seq() == (None, 0)
    topic.publish(1)
    topic.publish(2)
    assert topic.latest_with_seq() == (2, 2)
    assert topic.wait_for_new(2, timeout=0.01) is None
    assert topic.wait_for_new(1, timeout=0.01) == (2, 2)


def test_topic_wait_wakes_on_publish() -> None:
    topic: Topic[str] = Topic("t")
    threading.Timer(0.02, topic.publish, args=("frame",)).start()
    assert topic.wait_for_new(0, timeout=1.0) == ("frame", 1)


def test_queue_drop_oldest_counts_drops() -> None:
    q: BoundedQueue[int] = BoundedQueue("q", 2)
    assert q.put(1)
    assert q.put(2)
    assert not q.put(3)
    assert q.drain() == [2, 3]
    assert (q.dropped, q.high_water) == (1, 2)


def test_queue_drop_newest() -> None:
    q: BoundedQueue[int] = BoundedQueue("q", 1, OverflowPolicy.DROP_NEWEST)
    q.put(1)
    assert not q.put(2)
    assert q.get(timeout=0.0) == 1
    assert q.get(timeout=0.0) is None


def test_bus_is_typed_and_shares_channels() -> None:
    bus = MessageBus()
    key = TopicKey("x", int)
    assert bus.topic(key) is bus.topic(key)
    with pytest.raises(TypeError):
        bus.queue(key)
    with pytest.raises(TypeError):
        bus.topic(TopicKey("x", str))
    events = bus.broadcast(TopicKey("ev", str), maxsize=4)
    a, b = events.subscribe("a"), events.subscribe("b")
    events.publish("goal")
    assert (a.drain(), b.drain()) == (["goal"], ["goal"])
    bus.queue(TopicKey("cmd", int)).put(3)
    assert bus.queue_stats()["cmd"] == (1, 0, 1)


class Recorder(Module):
    def __init__(self, name: str, log: list[tuple[str, float]]) -> None:
        self.name = name
        self.log = log

    def step(self, now: float) -> None:
        self.log.append((self.name, round(now, 6)))


def test_sequential_executor_is_ordered_and_deterministic() -> None:
    def run() -> list[tuple[str, float]]:
        log: list[tuple[str, float]] = []
        ex = SequentialExecutor(SimClock())
        fast = ex.add_group("fast", 20.0)
        fast.add(Recorder("a", log)).add(Recorder("b", log), divider=2)
        ex.add_group("slow", 10.0).add(Recorder("c", log))
        ex.run_for(0.2)
        ex.shutdown()
        return log

    log = run()
    assert log[:5] == [("a", 0.0), ("b", 0.0), ("c", 0.0), ("a", 0.05), ("a", 0.1)]
    assert sum(1 for n, _ in log if n == "a") == 5
    assert sum(1 for n, _ in log if n == "b") == 3
    assert sum(1 for n, _ in log if n == "c") == 3
    assert run() == log


class Flaky(Module):
    name = "flaky"

    def __init__(self, fail_times: int, exc: Exception) -> None:
        self.fail_times = fail_times
        self.exc = exc
        self.calls = 0

    def step(self, now: float) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc


def test_error_policy_degraded_then_recovers() -> None:
    ex = SequentialExecutor(SimClock(), max_consecutive_errors=5)
    mod = Flaky(2, RuntimeError("glitch"))
    ex.add_group("g", 10.0).add(mod)
    ex.step()
    assert ex.health.snapshot()["flaky"].health is Health.DEGRADED
    ex.step()
    ex.step()
    report = ex.health.snapshot()["flaky"]
    assert (report.health, report.total_errors, report.consecutive_errors) == (Health.OK, 2, 0)


def test_error_policy_fails_after_limit_and_stops_stepping() -> None:
    ex = SequentialExecutor(SimClock(), max_consecutive_errors=3)
    mod = Flaky(100, RuntimeError("broken"))
    ex.add_group("g", 10.0).add(mod)
    ex.run_for(1.0)
    assert mod.calls == 3
    assert ex.health.failed_critical() == ["flaky"]


def test_fatal_error_fails_immediately() -> None:
    ex = SequentialExecutor(SimClock(), max_consecutive_errors=10)
    mod = Flaky(1, ConfigError("bad"))
    ex.add_group("g", 10.0).add(mod)
    ex.run_for(0.5)
    assert mod.calls == 1
    assert ex.health.snapshot()["flaky"].health is Health.FAILED


class Ticker(Service):
    name = "ticker"

    def __init__(self) -> None:
        self.ticks = 0
        self.closed = False

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(0.005):
            self.ticks += 1

    def close(self) -> None:
        self.closed = True


class Crasher(Service):
    name = "crasher"

    def run(self, stop_event: threading.Event) -> None:
        raise OSError("serial port vanished")


def test_threaded_executor_runs_groups_and_services() -> None:
    log: list[tuple[str, float]] = []
    ex = ThreadedExecutor(MonotonicClock(), shutdown_timeout_s=1.0)
    ex.add_group("g", 50.0).add(Recorder("a", log))
    ticker = Ticker()
    ex.add_service(ticker)
    ex.add_service(Crasher())
    ex.start()
    time.sleep(0.3)
    ex.shutdown()
    assert 8 <= len(log) <= 20
    assert ticker.ticks > 5
    assert ticker.closed
    health = ex.health.snapshot()
    assert health["crasher"].health is Health.FAILED
    assert health["a"].health is Health.STOPPED
