"""JSON-lines recording of DebugSnapshots for offline analysis (tools/plot_run.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import IO, TYPE_CHECKING

from rtkad.common.log import get_logger
from rtkad.runtime.module import Module
from rtkad.visualization.snapshot import collect_snapshot

if TYPE_CHECKING:
    from rtkad.app.stack import Stack

log = get_logger(__name__)


class SnapshotRecorder(Module):
    name = "recorder"
    critical = False

    def __init__(self, stack: Stack, path: Path, period_s: float) -> None:
        self.stack = stack
        self.path = path
        self.period_s = period_s
        self._fh: IO[str] | None = None
        self._next = 0.0
        self.count = 0

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        log.info("recording debug snapshots to %s", self.path)

    def step(self, now: float) -> None:
        if self._fh is None or now + 1e-9 < self._next:
            return
        self._next = now + self.period_s
        snap = collect_snapshot(self.stack.bus, now)
        self._fh.write(json.dumps(snap.to_json(), ensure_ascii=False) + "\n")
        self.count += 1

    def stop(self) -> None:
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def attach_recorder(stack: Stack) -> SnapshotRecorder | None:
    path = stack.cfg.visualization.record_file
    if path is None:
        return None
    rec = SnapshotRecorder(stack, stack.cfg.resolve(path), 1.0 / stack.cfg.visualization.rate_hz)
    stack.executor.groups[0].add(rec)
    return rec


def load_recording(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
