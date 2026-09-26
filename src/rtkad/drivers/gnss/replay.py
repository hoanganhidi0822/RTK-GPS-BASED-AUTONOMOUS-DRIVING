"""Replay of recorded GNSS logs (CSV written by the prototype's ROS GPS node).

CSV header: ``timestamp,latitude,longitude,heading,sat_count,rtk_status,speed,age``
with ``speed`` in km/h ($GPVTG) and ``rtk_status`` as the prototype's text labels.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from rtkad.common.errors import DriverError
from rtkad.common.frames import FrameId
from rtkad.drivers.gnss.nmea import KMH_TO_MPS, quality_from_label
from rtkad.msgs.base import Header
from rtkad.msgs.localization import FixQuality, GnssFix
from rtkad.runtime.bus import BoundedQueue
from rtkad.runtime.module import Module


@dataclass(frozen=True, slots=True)
class GnssLogRow:
    t: float  # original timestamp [s]
    lat_deg: float
    lon_deg: float
    heading_deg: float
    satellites: int
    quality: FixQuality
    speed_kmh: float
    age_s: float


def load_gnss_csv(path: Path) -> list[GnssLogRow]:
    rows: list[GnssLogRow] = []
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh), 2):
                try:
                    rows.append(
                        GnssLogRow(
                            float(r["timestamp"]),
                            float(r["latitude"]),
                            float(r["longitude"]),
                            float(r["heading"]),
                            int(float(r["sat_count"])),
                            quality_from_label(r["rtk_status"]),
                            float(r["speed"]),
                            float(r["age"]),
                        )
                    )
                except (KeyError, ValueError) as exc:
                    raise DriverError(f"{path}:{i}: bad row: {exc}") from exc
    except OSError as exc:
        raise DriverError(f"cannot read {path}: {exc}") from exc
    rows.sort(key=lambda r: r.t)
    return rows


class GnssReplayModule(Module):
    """Publishes logged fixes in (scaled) real time relative to the first ``step``.

    Works with both executors: on a SimClock the replay is deterministic and as fast as the
    CPU allows; on the monotonic clock it reproduces the original timing.
    """

    name = "gnss_replay"

    def __init__(
        self, rows: list[GnssLogRow], out: BoundedQueue[GnssFix], speed: float = 1.0
    ) -> None:
        if not rows:
            raise DriverError("empty GNSS log")
        if speed <= 0.0:
            raise ValueError("replay speed must be > 0")
        self.rows = rows
        self.out = out
        self.speed = speed
        self._i = 0
        self._start: float | None = None

    @property
    def finished(self) -> bool:
        return self._i >= len(self.rows)

    @property
    def duration(self) -> float:
        return (self.rows[-1].t - self.rows[0].t) / self.speed

    def step(self, now: float) -> None:
        if self._start is None:
            self._start = now
        t0 = self.rows[0].t
        while self._i < len(self.rows):
            row = self.rows[self._i]
            stamp = self._start + (row.t - t0) / self.speed
            if stamp > now:
                break
            self.out.put(
                GnssFix(
                    header=Header(stamp, FrameId.WGS84, self._i + 1),
                    lat_deg=row.lat_deg,
                    lon_deg=row.lon_deg,
                    heading_deg=row.heading_deg,
                    speed_mps=row.speed_kmh * KMH_TO_MPS,
                    quality=row.quality,
                    satellites=row.satellites,
                    correction_age_s=row.age_s,
                )
            )
            self._i += 1
