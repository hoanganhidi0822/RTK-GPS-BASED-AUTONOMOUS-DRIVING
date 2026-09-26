"""In-process message bus.

Three channel types, chosen per data flow:

:class:`Topic`
    Single-slot *latest value* mailbox. Readers always get the newest message and never
    block; intermediate values may be skipped. Used for state-like data sampled by periodic
    modules (vehicle state, trajectory, perception result, camera frame). Each publication
    increments a sequence number so consumers can detect "nothing new" and staleness.
:class:`BoundedQueue`
    FIFO producer/consumer queue with a fixed capacity and an explicit overflow policy
    (drop oldest by default) and drop counters. Used where every item matters and order is
    important (GNSS epochs, operator commands).
:class:`Broadcast`
    Fan-out of events to several subscribers, each with its own bounded queue
    (HMI/audio/logging events).

All operations hold a lock only for O(1) work, so there is no lock contention worth
mentioning and no possibility of deadlock (no channel lock is ever held while calling user
code or acquiring another lock).
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar, cast

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TopicKey(Generic[T]):
    """Typed name of a channel: ``TopicKey("planning/output", PlannerOutput)``."""

    name: str
    msg_type: type[T]


class Topic(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._cond = threading.Condition(threading.Lock())
        self._msg: T | None = None
        self._seq = 0

    def publish(self, msg: T) -> int:
        with self._cond:
            self._msg = msg
            self._seq += 1
            seq = self._seq
            self._cond.notify_all()
        return seq

    def latest(self) -> T | None:
        with self._cond:
            return self._msg

    def latest_with_seq(self) -> tuple[T | None, int]:
        with self._cond:
            return self._msg, self._seq

    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq

    def wait_for_new(self, last_seq: int, timeout: float | None) -> tuple[T, int] | None:
        """Block until a message newer than ``last_seq`` is published (or timeout)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > last_seq, timeout):
                return None
            assert self._msg is not None
            return self._msg, self._seq


class OverflowPolicy(Enum):
    DROP_OLDEST = "drop_oldest"  # keep the newest items (commands, sensor epochs)
    DROP_NEWEST = "drop_newest"  # reject the incoming item


class BoundedQueue(Generic[T]):
    def __init__(
        self, name: str, maxsize: int, policy: OverflowPolicy = OverflowPolicy.DROP_OLDEST
    ) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.name = name
        self.maxsize = maxsize
        self.policy = policy
        self._items: deque[T] = deque()
        self._cond = threading.Condition(threading.Lock())
        self._dropped = 0
        self._high_water = 0

    def put(self, item: T) -> bool:
        """Enqueue ``item``; returns ``False`` if an item had to be dropped."""
        with self._cond:
            ok = True
            if len(self._items) >= self.maxsize:
                self._dropped += 1
                ok = False
                if self.policy is OverflowPolicy.DROP_NEWEST:
                    return False
                self._items.popleft()
            self._items.append(item)
            self._high_water = max(self._high_water, len(self._items))
            self._cond.notify()
            return ok

    def get(self, timeout: float | None = None) -> T | None:
        with self._cond:
            if not self._cond.wait_for(lambda: len(self._items) > 0, timeout):
                return None
            return self._items.popleft()

    def get_nowait(self) -> T | None:
        with self._cond:
            return self._items.popleft() if self._items else None

    def drain(self) -> list[T]:
        with self._cond:
            items = list(self._items)
            self._items.clear()
            return items

    def qsize(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def dropped(self) -> int:
        with self._cond:
            return self._dropped

    @property
    def high_water(self) -> int:
        with self._cond:
            return self._high_water


class Broadcast(Generic[T]):
    """Fan-out channel: every subscriber receives every item (bounded per subscriber)."""

    def __init__(self, name: str, maxsize: int) -> None:
        self.name = name
        self.maxsize = maxsize
        self._subs: list[BoundedQueue[T]] = []
        self._lock = threading.Lock()

    def subscribe(self, subscriber: str) -> BoundedQueue[T]:
        q: BoundedQueue[T] = BoundedQueue(f"{self.name}->{subscriber}", self.maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def publish(self, item: T) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            q.put(item)


class MessageBus:
    """Registry of channels, created once by the composition root."""

    def __init__(self, default_queue_size: int = 32) -> None:
        self.default_queue_size = default_queue_size
        self._channels: dict[str, Any] = {}
        self._types: dict[str, type[Any]] = {}
        self._lock = threading.Lock()

    def _get(self, key: TopicKey[T], kind: type[Any], factory: Any) -> Any:
        with self._lock:
            ch = self._channels.get(key.name)
            if ch is None:
                ch = factory()
                self._channels[key.name] = ch
                self._types[key.name] = key.msg_type
            elif not isinstance(ch, kind):
                raise TypeError(f"channel '{key.name}' is a {type(ch).__name__}, not {kind}")
            elif self._types[key.name] is not key.msg_type:
                raise TypeError(f"channel '{key.name}' carries {self._types[key.name]}")
            return ch

    def topic(self, key: TopicKey[T]) -> Topic[T]:
        return cast(Topic[T], self._get(key, Topic, lambda: Topic[T](key.name)))

    def queue(self, key: TopicKey[T], maxsize: int | None = None) -> BoundedQueue[T]:
        size = maxsize or self.default_queue_size
        return cast(
            BoundedQueue[T], self._get(key, BoundedQueue, lambda: BoundedQueue[T](key.name, size))
        )

    def broadcast(self, key: TopicKey[T], maxsize: int | None = None) -> Broadcast[T]:
        size = maxsize or self.default_queue_size
        return cast(Broadcast[T], self._get(key, Broadcast, lambda: Broadcast[T](key.name, size)))

    def queue_stats(self) -> dict[str, tuple[int, int, int]]:
        """``name -> (size, dropped, high_water)`` for every queue (metrics / debugging)."""
        with self._lock:
            channels = dict(self._channels)
        return {
            name: (ch.qsize(), ch.dropped, ch.high_water)
            for name, ch in channels.items()
            if isinstance(ch, BoundedQueue)
        }
