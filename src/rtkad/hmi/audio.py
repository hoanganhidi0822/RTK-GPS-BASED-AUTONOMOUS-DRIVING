"""Audio announcements driven by system events (one worker thread, bounded queue).

The prototype created a new thread per sound and blocked the Qt event loop with
``wait_done()``; here playback is fire-and-forget from a single worker.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Protocol

from rtkad.common.log import get_logger
from rtkad.msgs.system import Event
from rtkad.runtime.bus import BoundedQueue
from rtkad.runtime.module import Service

log = get_logger(__name__)
POLL_S = 0.2


class Player(Protocol):
    def play(self, path: Path) -> None: ...
    def stop(self) -> None: ...


class SimpleAudioPlayer:
    """``simpleaudio`` backend (lazy import); stops the previous clip before a new one."""

    def __init__(self) -> None:
        import simpleaudio

        self._sa: Any = simpleaudio
        self._current: Any = None

    def play(self, path: Path) -> None:
        self.stop()
        self._current = self._sa.WaveObject.from_wave_file(str(path)).play()

    def stop(self) -> None:
        if self._current is not None and self._current.is_playing():
            self._current.stop()
        self._current = None


class LogPlayer:
    """Fallback when no audio backend is available."""

    def __init__(self) -> None:
        self.played: list[Path] = []

    def play(self, path: Path) -> None:
        self.played.append(path)
        log.info("[audio] %s", path.name)

    def stop(self) -> None:
        pass


def default_player() -> Player:
    try:
        return SimpleAudioPlayer()
    except ImportError:
        log.warning("simpleaudio not installed: audio announcements are logged only")
        return LogPlayer()


class AudioAnnouncer(Service):
    name = "audio"
    critical = False

    def __init__(
        self,
        events: BoundedQueue[Event],
        sounds: dict[str, Path],
        poi_audio: dict[str, Path],
        player: Player | None = None,
    ) -> None:
        self.events = events
        self.sounds = sounds
        self.poi_audio = poi_audio
        self.player = player or default_player()

    def resolve(self, event: Event) -> Path | None:
        if event.name == "poi_entered":
            return self.poi_audio.get(event.detail)
        return self.sounds.get(event.name)

    def handle(self, event: Event) -> None:
        path = self.resolve(event)
        if path is None:
            return
        if not path.exists():
            log.warning("audio file missing: %s", path)
            return
        try:
            self.player.play(path)
        except (OSError, RuntimeError) as exc:
            log.error("audio playback failed for %s: %s", path, exc)

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            event = self.events.get(timeout=POLL_S)
            if event is not None:
                self.handle(event)
        self.player.stop()
