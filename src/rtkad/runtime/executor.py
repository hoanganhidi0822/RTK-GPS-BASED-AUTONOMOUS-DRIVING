"""Executors: who runs which module, when, and in which thread.

Modules are grouped into :class:`TaskGroup` s. A group is ticked at a fixed rate and runs
its modules *sequentially in a fixed order* (e.g. localization -> system -> planning ->
control), which gives each cycle a deterministic data flow with minimal latency. A module
can run every N-th tick of its group (``divider``).

:class:`SequentialExecutor`
    Single thread, driven by a :class:`~rtkad.common.clock.SimClock`. Groups are interleaved
    by their next deadline (ties broken by registration order), so a simulation or replay run
    is bit-for-bit reproducible. Services are not allowed (use simulated modules instead).
:class:`ThreadedExecutor`
    One thread per group (fixed-rate loop with deadline scheduling and overrun accounting,
    no catch-up bursts) plus one thread per :class:`~rtkad.runtime.module.Service`
    (blocking I/O / GPU work). The caller's thread stays free for the GUI.

Error policy (both executors): an exception in ``step`` is logged (throttled, with
traceback), counted and the module is marked DEGRADED; after
``max_consecutive_errors`` consecutive failures, or immediately for a FATAL
:class:`~rtkad.common.errors.RtkadError`, the module is marked FAILED and is no longer
stepped. The safety monitor turns a FAILED critical module into an emergency stop.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

from rtkad.common.clock import Clock, SimClock
from rtkad.common.errors import RtkadError, Severity
from rtkad.common.log import Throttle, get_logger, set_cycle
from rtkad.common.metrics import MetricsRegistry
from rtkad.runtime.module import Health, HealthRegistry, Module, ModuleReport, Service

log = get_logger(__name__)


@dataclass
class _ModuleSlot:
    module: Module
    divider: int
    consecutive_errors: int = 0
    total_errors: int = 0
    last_error: str | None = None
    health: Health = Health.OK


@dataclass
class TaskGroup:
    """Modules ticked together, in order, at ``rate_hz``."""

    name: str
    rate_hz: float
    slots: list[_ModuleSlot] = field(default_factory=list)
    tick: int = 0

    def add(self, module: Module, divider: int = 1) -> TaskGroup:
        if divider < 1:
            raise ValueError("divider must be >= 1")
        self.slots.append(_ModuleSlot(module, divider))
        return self

    @property
    def period(self) -> float:
        return 1.0 / self.rate_hz


class _ExecutorBase:
    def __init__(
        self,
        clock: Clock,
        *,
        metrics: MetricsRegistry | None = None,
        health: HealthRegistry | None = None,
        max_consecutive_errors: int = 10,
    ) -> None:
        self.clock = clock
        self.metrics = metrics or MetricsRegistry()
        self.health = health or HealthRegistry()
        self.max_consecutive_errors = max_consecutive_errors
        self.groups: list[TaskGroup] = []
        self._throttle = Throttle(2.0)
        self._started = False

    def add_group(self, name: str, rate_hz: float) -> TaskGroup:
        if rate_hz <= 0.0:
            raise ValueError("rate_hz must be > 0")
        if any(g.name == name for g in self.groups):
            raise ValueError(f"duplicate group {name}")
        group = TaskGroup(name, rate_hz)
        self.groups.append(group)
        return group

    def _all_slots(self) -> list[_ModuleSlot]:
        return [s for g in self.groups for s in g.slots]

    def _report(self, slot: _ModuleSlot) -> None:
        self.health.update(
            ModuleReport(
                slot.module.name,
                slot.health,
                slot.module.critical,
                slot.consecutive_errors,
                slot.total_errors,
                slot.last_error,
            )
        )

    def _start_modules(self) -> None:
        for slot in self._all_slots():
            try:
                slot.module.start()
            except Exception as exc:
                # Fail fast: a module that cannot start makes the stack unusable.
                log.critical("module %s failed to start: %s", slot.module.name, exc)
                self._stop_modules()
                raise
            self._report(slot)

    def _stop_modules(self) -> None:
        for slot in reversed(self._all_slots()):
            try:
                slot.module.stop()
            except Exception:
                log.exception("module %s raised during stop", slot.module.name)
            slot.health = Health.STOPPED
            self._report(slot)

    def _run_group_tick(self, group: TaskGroup, now: float) -> None:
        set_cycle(group.tick)
        for slot in group.slots:
            if slot.health is Health.FAILED or group.tick % slot.divider != 0:
                continue
            t0 = time.perf_counter()
            try:
                slot.module.step(now)
            except Exception as exc:  # noqa: BLE001 - supervisor boundary: logged + escalated
                self._handle_error(slot, exc)
            else:
                if slot.consecutive_errors:
                    log.info("module %s recovered", slot.module.name)
                slot.consecutive_errors = 0
                if slot.health is Health.DEGRADED:
                    slot.health = Health.OK
                    self._report(slot)
            finally:
                self.metrics.observe(f"step.{slot.module.name}", time.perf_counter() - t0)
        group.tick += 1

    def _handle_error(self, slot: _ModuleSlot, exc: BaseException) -> None:
        slot.consecutive_errors += 1
        slot.total_errors += 1
        slot.last_error = f"{type(exc).__name__}: {exc}"
        fatal = isinstance(exc, RtkadError) and exc.severity is Severity.FATAL
        self.metrics.increment(f"errors.{slot.module.name}")
        if fatal or slot.consecutive_errors >= self.max_consecutive_errors:
            slot.health = Health.FAILED
            log.critical(
                "module %s FAILED after %d consecutive error(s): %s\n%s",
                slot.module.name,
                slot.consecutive_errors,
                slot.last_error,
                "".join(traceback.format_exception(exc)),
            )
        else:
            slot.health = Health.DEGRADED
            allowed, suppressed = self._throttle.ready(slot.module.name)
            if allowed:
                log.error(
                    "module %s step error (%d consecutive, %d suppressed): %s\n%s",
                    slot.module.name,
                    slot.consecutive_errors,
                    suppressed,
                    slot.last_error,
                    "".join(traceback.format_exception(exc)),
                )
        self._report(slot)


class SequentialExecutor(_ExecutorBase):
    """Deterministic single-threaded executor on a simulated clock."""

    def __init__(
        self,
        clock: SimClock,
        *,
        metrics: MetricsRegistry | None = None,
        health: HealthRegistry | None = None,
        max_consecutive_errors: int = 10,
    ) -> None:
        super().__init__(
            clock, metrics=metrics, health=health, max_consecutive_errors=max_consecutive_errors
        )
        self.sim_clock = clock
        self._deadlines: list[float] = []

    def start(self) -> None:
        if self._started:
            raise RuntimeError("executor already started")
        self._start_modules()
        t0 = self.clock.now()
        self._deadlines = [t0 for _ in self.groups]
        self._started = True

    def step(self) -> float:
        """Run the next due group tick; returns the time it ran at."""
        if not self._started:
            self.start()
        i = min(range(len(self.groups)), key=lambda k: (self._deadlines[k], k))
        deadline = self._deadlines[i]
        self.sim_clock.set(max(deadline, self.sim_clock.now()))
        group = self.groups[i]
        self._run_group_tick(group, deadline)
        self._deadlines[i] = deadline + group.period
        return deadline

    def run_for(self, duration: float) -> None:
        if not self._started:
            self.start()
        end = self.clock.now() + duration
        while min(self._deadlines) <= end:
            self.step()
        self.sim_clock.set(max(end, self.sim_clock.now()))

    def run_until(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Step until ``predicate()`` is true; returns False on timeout (sim time)."""
        if not self._started:
            self.start()
        end = self.clock.now() + timeout
        while self.clock.now() <= end:
            self.step()
            if predicate():
                return True
        return False

    def shutdown(self) -> None:
        if self._started:
            self._stop_modules()
            self._started = False


class ThreadedExecutor(_ExecutorBase):
    """Real-time executor: one thread per group and per service."""

    def __init__(
        self,
        clock: Clock,
        *,
        shutdown_timeout_s: float = 2.0,
        metrics: MetricsRegistry | None = None,
        health: HealthRegistry | None = None,
        max_consecutive_errors: int = 10,
    ) -> None:
        super().__init__(
            clock, metrics=metrics, health=health, max_consecutive_errors=max_consecutive_errors
        )
        self.shutdown_timeout_s = shutdown_timeout_s
        self.services: list[Service] = []
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._fatal = threading.Event()

    def add_service(self, service: Service) -> None:
        if self._started:
            raise RuntimeError("cannot add services after start")
        self.services.append(service)

    @property
    def stop_event(self) -> threading.Event:
        return self._stop

    def start(self) -> None:
        if self._started:
            raise RuntimeError("executor already started")
        self._start_modules()
        for service in self.services:
            t = threading.Thread(
                target=self._service_main, args=(service,), name=service.name, daemon=True
            )
            self._threads.append(t)
        for group in self.groups:
            t = threading.Thread(
                target=self._group_main, args=(group,), name=f"grp-{group.name}", daemon=True
            )
            self._threads.append(t)
        self._started = True
        for t in self._threads:
            t.start()
        log.info(
            "executor started: groups=%s services=%s",
            [f"{g.name}@{g.rate_hz:g}Hz" for g in self.groups],
            [s.name for s in self.services],
        )

    def _group_main(self, group: TaskGroup) -> None:
        period = group.period
        deadline = self.clock.now()
        while not self._stop.is_set():
            now = self.clock.now()
            self._run_group_tick(group, now)
            self.metrics.rate(f"rate.{group.name}").tick()
            deadline += period
            late = self.clock.now() - deadline
            if late > 0.0:
                # Overrun: skip the missed ticks instead of bursting to catch up.
                missed = int(late // period) + 1
                self.metrics.increment(f"overrun.{group.name}", missed)
                deadline += missed * period
            if not self.clock.sleep_until(deadline, self._stop):
                break

    def _service_main(self, service: Service) -> None:
        self.health.update(ModuleReport(service.name, Health.OK, service.critical, 0, 0, None))
        try:
            service.run(self._stop)
        except Exception as exc:
            log.critical("service %s crashed: %s", service.name, exc, exc_info=True)
            self.health.update(
                ModuleReport(service.name, Health.FAILED, service.critical, 1, 1, f"{exc!r}"[:200])
            )
            if service.critical:
                self._fatal.set()
        else:
            if not self._stop.is_set():
                log.error("service %s returned unexpectedly", service.name)

    def wait(self, timeout: float | None = None) -> bool:
        """Block the caller until stop is requested; returns True if stopped."""
        return self._stop.wait(timeout)

    def request_stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        """Stop all threads (bounded wait), then modules and services in reverse order."""
        if not self._started:
            return
        self._stop.set()
        deadline = time.monotonic() + self.shutdown_timeout_s
        for t in self._threads:
            t.join(max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                log.error("thread %s did not stop within %.1fs", t.name, self.shutdown_timeout_s)
        self._stop_modules()
        for service in reversed(self.services):
            try:
                service.close()
            except Exception:
                log.exception("service %s raised during close", service.name)
        self._started = False
        log.info("executor stopped")
