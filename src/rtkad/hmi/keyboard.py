"""Terminal HMI: reads command lines from stdin in its own thread."""

from __future__ import annotations

import os
import select
import sys
import threading
from typing import TextIO

from rtkad.common.clock import Clock
from rtkad.common.log import get_logger
from rtkad.hmi.commands import HELP, parse_command
from rtkad.msgs.system import Command
from rtkad.runtime.bus import BoundedQueue
from rtkad.runtime.module import Service

log = get_logger(__name__)
POLL_S = 0.2


class KeyboardHmi(Service):
    name = "keyboard_hmi"
    critical = False

    def __init__(self, out: BoundedQueue[Command], clock: Clock, stream: TextIO | None = None):
        self.out = out
        self.clock = clock
        self.stream = stream or sys.stdin

    def run(self, stop_event: threading.Event) -> None:
        print(HELP, file=sys.stderr)
        fd = self.stream.fileno()
        pending = ""
        while not stop_event.is_set():
            ready, _, _ = select.select([fd], [], [], POLL_S)
            if not ready:
                continue
            # read the raw fd: a buffered readline() would hide further lines from select()
            chunk = os.read(fd, 4096)
            if not chunk:  # EOF (stdin closed / not interactive)
                return
            pending += chunk.decode("utf-8", errors="replace")
            *lines, pending = pending.split("\n")
            for line in lines:
                self._handle(line)

    def _handle(self, line: str) -> None:
        cmd = parse_command(line, "keyboard", self.clock.now())
        if cmd is None:
            if line.strip():
                print(f"unknown command: {line.strip()!r}\n{HELP}", file=sys.stderr)
            return
        if not self.out.put(cmd):
            log.warning("command queue full: oldest command dropped")
