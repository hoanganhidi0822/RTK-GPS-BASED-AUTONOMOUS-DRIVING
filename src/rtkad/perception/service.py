"""Perception worker thread: newest camera frame -> PerceptionResult."""

from __future__ import annotations

import threading

import numpy as np

from rtkad.common.clock import Clock
from rtkad.common.frames import FrameId
from rtkad.common.log import Throttle, get_logger
from rtkad.common.metrics import MetricsRegistry
from rtkad.msgs.base import Header
from rtkad.msgs.perception import CameraFrame, PerceptionResult
from rtkad.msgs.system import SafetyStatus
from rtkad.perception.pipeline import PerceptionPipeline
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Service

log = get_logger(__name__)
FRAME_WAIT_S = 0.2  # bounded wait so the thread can observe the stop event


class PerceptionService(Service):
    """Event-driven: wakes up on every new camera frame (latest only, no backlog).

    GPU inference releases the GIL, so a thread (not a process) is sufficient: frames are
    shared zero-copy and only small result objects cross the thread boundary.
    """

    name = "perception"

    def __init__(
        self,
        pipeline: PerceptionPipeline,
        frames: Topic[CameraFrame],
        safety: Topic[SafetyStatus],
        out: Topic[PerceptionResult],
        clock: Clock,
        camera_timeout_s: float,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.frames = frames
        self.safety = safety
        self.out = out
        self.clock = clock
        self.camera_timeout_s = camera_timeout_s
        self.metrics = metrics or MetricsRegistry()
        self._throttle = Throttle(5.0)

    def warmup(self, iterations: int, width: int, height: int) -> None:
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        for model in (self.pipeline.detector, self.pipeline.depth, self.pipeline.segmenter):
            warm = getattr(model, "warmup", None)
            if warm is not None and iterations > 0:
                warm(dummy, iterations)

    def run(self, stop_event: threading.Event) -> None:
        last_seq = 0
        last_frame_time = self.clock.now()
        while not stop_event.is_set():
            got = self.frames.wait_for_new(last_seq, FRAME_WAIT_S)
            now = self.clock.now()
            if got is None:
                if now - last_frame_time > self.camera_timeout_s:
                    if self._throttle.ready("camera")[0]:
                        log.error("no camera frame for %.1fs", now - last_frame_time)
                    self.out.publish(
                        PerceptionResult(
                            Header(now, FrameId.BASE_LINK), -1, (), now, None, None, camera_ok=False
                        )
                    )
                continue
            frame, last_seq = got
            last_frame_time = frame.header.stamp
            safety = self.safety.latest()
            road_following = bool(safety and safety.use_road_following)
            result = self.pipeline.process(frame, road_following)
            self.out.publish(result)
            self.metrics.observe("perception.latency", now - frame.header.stamp)
            self.metrics.rate("perception.rate").tick()
