"""Which model runs on which camera frame.

Prototype schedule (kept as default): detection + depth on every 3rd frame; when the road
following fallback is active, segmentation on every frame and detection + depth on every
4th frame. Results between inferences are *not* re-published as if they were new: every
object list carries the capture stamp of the frame it was measured on.
"""

from __future__ import annotations

from dataclasses import dataclass

from rtkad.config.schema import SchedulerConfig


@dataclass(frozen=True, slots=True)
class InferencePlan:
    detect: bool  # run detector + depth estimator
    segment: bool  # run road segmentation


class InferenceScheduler:
    def __init__(self, cfg: SchedulerConfig, segmentation_available: bool = True) -> None:
        self.cfg = cfg
        self.segmentation_available = segmentation_available
        self._frame = 2  # prototype counter started at 2 and was incremented first

    def next(self, road_following: bool) -> InferencePlan:
        self._frame += 1
        c = self.cfg
        if road_following and self.segmentation_available:
            return InferencePlan(
                detect=self._frame % c.detect_every_n_frames_road_following == 0,
                segment=self._frame % c.segment_every_n_frames == 0,
            )
        return InferencePlan(detect=self._frame % c.detect_every_n_frames == 0, segment=False)
