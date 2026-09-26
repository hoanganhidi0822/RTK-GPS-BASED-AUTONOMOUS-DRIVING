"""Camera capture thread (OpenCV) with lens undistortion.

Frames are published to a latest-value topic: the perception thread always processes the
newest frame and never builds up a backlog (drop-old / minimum latency). Rectification is
done here once so every consumer sees the same undistorted image.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from rtkad.common.clock import Clock
from rtkad.common.errors import DriverError
from rtkad.common.frames import FrameId
from rtkad.common.log import Throttle, get_logger
from rtkad.common.metrics import MetricsRegistry
from rtkad.config.schema import CameraConfig, CameraSourceType
from rtkad.drivers.serial_port import Backoff
from rtkad.msgs.base import Header
from rtkad.msgs.perception import CameraFrame
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Service

log = get_logger(__name__)
MAX_READ_FAILURES = 10  # consecutive failed reads before the device is reopened


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise DriverError("opencv is not installed (pip install rtkad[hw])") from exc
    return cv2


class CameraService(Service):
    name = "camera"

    def __init__(
        self,
        cfg: CameraConfig,
        out: Topic[CameraFrame],
        clock: Clock,
        camera_matrix_file: Path | None,
        distortion_file: Path | None,
        video_path: Path | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.out = out
        self.clock = clock
        self.metrics = metrics or MetricsRegistry()
        self.video_path = video_path
        self._cap: Any = None
        self._maps: tuple[Any, Any] | None = None
        self._seq = 0
        self._throttle = Throttle(5.0)
        if cfg.undistort and camera_matrix_file is not None and distortion_file is not None:
            cv2 = _cv2()
            k = np.loadtxt(camera_matrix_file, dtype=np.float32)
            d = np.loadtxt(distortion_file, dtype=np.float32)
            size = (cfg.width_px, cfg.height_px)
            self._maps = cv2.initUndistortRectifyMap(k, d, None, k, size, cv2.CV_16SC2)

    def _open(self) -> None:
        cv2 = _cv2()
        if self.cfg.source is CameraSourceType.VIDEO:
            if self.video_path is None or not self.video_path.exists():
                raise DriverError(f"video file not found: {self.video_path}")
            cap = cv2.VideoCapture(str(self.video_path))
        else:
            cap = cv2.VideoCapture(self.cfg.device_index)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        if not cap.isOpened():
            cap.release()
            raise DriverError(f"cannot open camera source {self.cfg.source.value}")
        self._cap = cap
        log.info("camera opened (%s)", self.cfg.source.value)

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def run(self, stop_event: threading.Event) -> None:
        if self.cfg.source is CameraSourceType.NONE:
            return
        cv2 = _cv2()
        backoff = Backoff(self.cfg.reopen_backoff_s, 8.0 * self.cfg.reopen_backoff_s)
        failures = 0
        period = 1.0 / self.cfg.fps
        while not stop_event.is_set():
            if self._cap is None:
                try:
                    self._open()
                    backoff.reset()
                except DriverError as exc:
                    if self._throttle.ready("open")[0]:
                        log.error("%s (retrying)", exc)
                    stop_event.wait(backoff.next())
                    continue
            t_read = time.perf_counter()
            ok, frame = self._cap.read()
            stamp = self.clock.now()
            if not ok or frame is None:
                failures += 1
                if self.cfg.source is CameraSourceType.VIDEO:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop recordings
                elif failures >= MAX_READ_FAILURES:
                    log.error("camera stopped delivering frames; reopening")
                    self._close()
                    failures = 0
                stop_event.wait(0.01)
                continue
            failures = 0
            if frame.shape[1] != self.cfg.width_px or frame.shape[0] != self.cfg.height_px:
                frame = cv2.resize(frame, (self.cfg.width_px, self.cfg.height_px))
            if self._maps is not None:
                frame = cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
            frame.flags.writeable = False
            self._seq += 1
            self.out.publish(
                CameraFrame(Header(stamp, FrameId.CAMERA, self._seq), self._seq, frame)
            )
            self.metrics.rate("camera.fps").tick()
            if self.cfg.source is CameraSourceType.VIDEO:
                stop_event.wait(max(0.0, period - (time.perf_counter() - t_read)))
        self._close()

    def close(self) -> None:
        self._close()
