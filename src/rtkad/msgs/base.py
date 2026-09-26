"""Message building blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rtkad.common.frames import FrameId


def frozen_array(values: ArrayLike, dtype: type = np.float64) -> NDArray[Any]:
    """Copy ``values`` into a new read-only numpy array."""
    arr: NDArray[Any] = np.array(values, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, slots=True)
class Header:
    stamp: float  # monotonic time the data refers to (measurement / capture time) [s]
    frame_id: FrameId  # frame in which the geometry of the message is expressed
    seq: int = 0  # per-publisher sequence number
