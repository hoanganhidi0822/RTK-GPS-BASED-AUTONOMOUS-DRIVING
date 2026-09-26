"""Pure NMEA 0183 parsing for the Sino GNSS M900 receiver.

Sentences used by the prototype:

``$GPYBM`` (proprietary GNSS/INS solution; field indices as used by the prototype)
    3 lat [deg, decimal], 4 lon [deg, decimal], 6 heading [deg, clockwise from north],
    7 pitch [deg], 8 roll [deg], 9/10/11 velocity north/east/up [m/s],
    17 solution status (GGA-style fix quality code), 18 satellites, 20 correction age [s]
``$GPGGA``
    2/3 lat ddmm.mmmm + N/S, 4/5 lon dddmm.mmmm + E/W, 6 fix quality, 7 satellites,
    8 HDOP, 13 age of differential corrections [s]
``$GPVTG``
    7 speed over ground [km/h]

A :class:`GnssEpochAssembler` turns the sentence stream into :class:`GnssFix` messages:
one fix per ``$GPYBM`` sentence, completed with the most recent ``$GPVTG`` speed and
``$GPGGA`` HDOP (and correction age if ``$GPYBM`` has none). The prototype mixed fields
from whatever sentences had arrived last.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rtkad.common.errors import ProtocolError
from rtkad.common.frames import FrameId
from rtkad.msgs.base import Header
from rtkad.msgs.localization import FixQuality, GnssFix

KMH_TO_MPS = 1.0 / 3.6


def checksum_ok(sentence: str) -> bool:
    """Validate the ``*hh`` checksum; sentences without one are accepted (legacy devices)."""
    if "*" not in sentence:
        return True
    body, _, given = sentence.lstrip("$").partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(given.strip()[:2], 16)
    except ValueError:
        return False


def split_sentence(sentence: str) -> list[str]:
    """Strip ``$`` and the checksum, split into fields (``fields[0]`` = talker + type).

    Raises ProtocolError on a bad checksum."""
    s = sentence.strip()
    if not s.startswith("$"):
        raise ProtocolError(f"not an NMEA sentence: {s[:20]!r}")
    if not checksum_ok(s):
        raise ProtocolError(f"checksum mismatch: {s[:20]!r}")
    return s[1:].split("*", 1)[0].split(",")


def _float(fields: list[str], i: int) -> float | None:
    if i >= len(fields) or not fields[i].strip():
        return None
    try:
        value = float(fields[i])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _int(fields: list[str], i: int) -> int | None:
    v = _float(fields, i)
    return None if v is None else int(v)


def dm_to_deg(value: float, hemisphere: str) -> float:
    """NMEA ``(d)ddmm.mmmm`` -> decimal degrees (negative for S/W)."""
    degrees = int(value / 100.0)
    minutes = value - degrees * 100.0
    out = degrees + minutes / 60.0
    return -out if hemisphere in ("S", "W") else out


@dataclass(frozen=True, slots=True)
class YbmData:
    lat_deg: float
    lon_deg: float
    heading_deg: float | None
    pitch_deg: float | None
    roll_deg: float | None
    quality: FixQuality
    satellites: int | None
    correction_age_s: float | None


@dataclass(frozen=True, slots=True)
class GgaData:
    lat_deg: float | None
    lon_deg: float | None
    quality: FixQuality
    satellites: int | None
    hdop: float | None
    correction_age_s: float | None


def parse_ybm(fields: list[str]) -> YbmData | None:
    if len(fields) < 21:
        return None
    lat, lon = _float(fields, 3), _float(fields, 4)
    if lat is None or lon is None:
        return None
    return YbmData(
        lat,
        lon,
        _float(fields, 6),
        _float(fields, 7),
        _float(fields, 8),
        FixQuality.from_code(_int(fields, 17)),
        _int(fields, 18),
        _float(fields, 20),
    )


def parse_gga(fields: list[str]) -> GgaData | None:
    if len(fields) < 14:
        return None
    lat_raw, lon_raw = _float(fields, 2), _float(fields, 4)
    lat = dm_to_deg(lat_raw, fields[3]) if lat_raw is not None else None
    lon = dm_to_deg(lon_raw, fields[5]) if lon_raw is not None else None
    quality_code = _int(fields, 6)
    return GgaData(
        lat,
        lon,
        FixQuality.from_code(quality_code if quality_code is not None else 0),
        _int(fields, 7),
        _float(fields, 8),
        _float(fields, 13),
    )


def parse_vtg_speed_kmh(fields: list[str]) -> float | None:
    return _float(fields, 7)


class GnssEpochAssembler:
    """Stateful sentence -> :class:`GnssFix` conversion (single-threaded use)."""

    def __init__(self, aux_max_age_s: float = 1.0) -> None:
        self.aux_max_age_s = aux_max_age_s  # VTG/GGA older than this are not attached
        self._speed_kmh: float | None = None
        self._speed_stamp = -math.inf
        self._gga: GgaData | None = None
        self._gga_stamp = -math.inf
        self._seq = 0
        self.rejected = 0

    def feed(self, sentence: str, stamp: float) -> GnssFix | None:
        """Consume one sentence received at ``stamp``; returns a fix on ``$GPYBM``."""
        try:
            fields = split_sentence(sentence)
        except ProtocolError:
            self.rejected += 1
            return None
        kind = fields[0][-3:]
        if kind == "VTG":
            speed = parse_vtg_speed_kmh(fields)
            if speed is not None:
                self._speed_kmh, self._speed_stamp = speed, stamp
            return None
        if kind == "GGA":
            gga = parse_gga(fields)
            if gga is not None:
                self._gga, self._gga_stamp = gga, stamp
            return None
        if kind != "YBM":
            return None
        ybm = parse_ybm(fields)
        if ybm is None:
            self.rejected += 1
            return None
        speed = self._speed_kmh if stamp - self._speed_stamp <= self.aux_max_age_s else None
        gga = self._gga if stamp - self._gga_stamp <= self.aux_max_age_s else None
        # correction age of the same epoch as the position; GGA only as a fallback
        age = ybm.correction_age_s
        if age is None and gga is not None:
            age = gga.correction_age_s
        self._seq += 1
        return GnssFix(
            header=Header(stamp, FrameId.WGS84, self._seq),
            lat_deg=ybm.lat_deg,
            lon_deg=ybm.lon_deg,
            heading_deg=ybm.heading_deg,
            speed_mps=None if speed is None else speed * KMH_TO_MPS,
            quality=ybm.quality,
            satellites=ybm.satellites,
            correction_age_s=age,
            hdop=None if gga is None else gga.hdop,
            pitch_deg=ybm.pitch_deg,
            roll_deg=ybm.roll_deg,
        )


RTK_STATUS_LABELS: dict[str, FixQuality] = {
    "rtk fixed": FixQuality.RTK_FIXED,
    "rtk float": FixQuality.RTK_FLOAT,
    "dgps": FixQuality.DGPS,
    "single": FixQuality.SINGLE,
    "rtk ins fusion": FixQuality.INS_FUSION,
    "fusion": FixQuality.INS_FUSION,
    "no fix": FixQuality.NO_FIX,
    "gps weak": FixQuality.NO_FIX,
}


def quality_from_label(label: str) -> FixQuality:
    """Prototype status strings (logs, ROS topic) -> :class:`FixQuality`."""
    return RTK_STATUS_LABELS.get(label.strip().lower(), FixQuality.UNKNOWN)
