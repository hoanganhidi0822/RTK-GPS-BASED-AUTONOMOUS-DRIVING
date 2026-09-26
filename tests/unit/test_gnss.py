from __future__ import annotations

import math
from functools import reduce
from pathlib import Path

import pytest

from legacy_support import load_legacy_module
from rtkad.common.clock import SimClock
from rtkad.common.frames import FrameId
from rtkad.config.schema import LocalizationConfig, MountConfig
from rtkad.drivers.gnss.nmea import (
    GnssEpochAssembler,
    checksum_ok,
    dm_to_deg,
    quality_from_label,
    split_sentence,
)
from rtkad.drivers.gnss.replay import GnssReplayModule, load_gnss_csv
from rtkad.localization.gnss_localizer import GnssLocalizer, HeadingRateLimiter, PoseHistory
from rtkad.localization.module import LocalizationModule
from rtkad.msgs.base import Header
from rtkad.msgs.localization import FixQuality, GnssFix, LocalizationStatus, VehicleState
from rtkad.runtime.bus import BoundedQueue, Topic
from rtkad.runtime.executor import SequentialExecutor

REPO = Path(__file__).resolve().parents[2]


def with_checksum(body: str) -> str:
    cs = reduce(lambda a, c: a ^ ord(c), body, 0)
    return f"${body}*{cs:02X}"


def ybm(lat: float, lon: float, heading: float, status: int = 4, age: float = 0.8) -> str:
    fields = [
        "GPYBM",
        "x",
        "123000.00",
        f"{lat:.10f}",
        f"{lon:.10f}",
        "10.0",
        f"{heading:.3f}",
        "0.5",
        "-0.2",
        "1.0",
        "0.1",
        "0.0",
        "",
        "",
        "",
        "",
        "",
        str(status),
        "31",
        "",
        f"{age:.1f}",
        "0",
    ]
    return with_checksum(",".join(fields))


VTG = with_checksum("GPVTG,184.3,T,,M,1.93,N,9.000,K,D")
GGA = with_checksum("GPGGA,123000.00,1051.1954220,N,10646.2908006,E,4,31,0.6,10.0,M,0,M,0.9,0000")


def test_checksum() -> None:
    assert checksum_ok(VTG)
    assert not checksum_ok(VTG[:-2] + "00")
    assert checksum_ok("$GPVTG,no,checksum")  # accepted for legacy devices
    assert split_sentence(VTG)[0] == "GPVTG"


def test_dm_to_deg() -> None:
    assert dm_to_deg(1051.1900053, "N") == pytest.approx(10.85316676, abs=1e-8)
    assert dm_to_deg(10646.29, "W") == pytest.approx(-106.771500, abs=1e-6)


def test_assembler_builds_fix_from_sentence_stream() -> None:
    asm = GnssEpochAssembler()
    assert asm.feed(VTG, 0.0) is None
    assert asm.feed(GGA, 0.01) is None
    fix = asm.feed(ybm(10.8532413900, 106.7715301217, 184.306), 0.02)
    assert fix is not None
    assert (fix.lat_deg, fix.lon_deg) == (10.85324139, 106.7715301217)
    assert fix.heading_deg == pytest.approx(184.306)
    assert fix.speed_mps == pytest.approx(9.0 / 3.6)
    assert fix.quality is FixQuality.RTK_FIXED
    assert fix.correction_age_s == pytest.approx(0.8)  # age of the YBM epoch itself
    assert fix.hdop == pytest.approx(0.6)
    assert fix.satellites == 31
    # stale auxiliary data is not attached
    late = asm.feed(ybm(10.85, 106.77, 10.0), 5.0)
    assert late is not None
    assert late.speed_mps is None
    assert asm.feed(VTG[:-2] + "00", 5.1) is None
    assert asm.rejected == 1


class FakeSerial:
    """Minimal pyserial stand-in to drive the legacy reader."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = [ln.encode() + b"\r\n" for ln in lines]
        self.is_open = True

    @property
    def in_waiting(self) -> int:
        return len(self.lines)

    def readline(self) -> bytes:
        return self.lines.pop(0)


@pytest.mark.legacy
def test_assembler_matches_legacy_reader() -> None:
    legacy = load_legacy_module("RTK_GPS/GPS_module.py", "legacy_gps_module")
    lines = [VTG, GGA, ybm(10.8522319567, 106.77139318, 184.3)]
    lat, lon, heading, sats, status, speed, age, _ = legacy.get_gps_data_for_dead_reckoning(
        FakeSerial(lines)
    )
    asm = GnssEpochAssembler()
    fix = None
    for i, line in enumerate(lines):
        fix = asm.feed(line, 0.01 * i) or fix
    assert fix is not None
    assert (fix.lat_deg, fix.lon_deg, fix.heading_deg) == pytest.approx((lat, lon, heading))
    assert fix.speed_mps * 3.6 == pytest.approx(speed)
    assert fix.correction_age_s == pytest.approx(age)
    assert fix.satellites == sats
    assert quality_from_label(status) is fix.quality


def test_heading_rate_limiter_wraps() -> None:
    lim = HeadingRateLimiter(80.0)
    assert lim.update(350.0, 0.0).heading_deg == 350.0
    r = lim.update(20.0, 0.1)  # +30 deg in 0.1 s > 8 deg allowed
    assert r.capped
    assert r.heading_deg == pytest.approx(358.0)
    assert lim.update(1.0, 0.2).heading_deg == pytest.approx(1.0)


def _fix(
    t: float,
    lat: float,
    lon: float,
    heading: float,
    q: FixQuality = FixQuality.RTK_FIXED,
    age: float = 0.5,
) -> GnssFix:
    return GnssFix(Header(t, FrameId.WGS84), lat, lon, heading, 2.0, q, 20, age)


def test_localizer_heading_smoothing_is_circular() -> None:
    cfg = LocalizationConfig(heading_max_rate_deg_s=1e6)
    loc = GnssLocalizer(cfg)
    for i, h in enumerate([359.0, 1.0, 359.0, 1.0, 0.0]):
        state = loc.process(_fix(0.1 * i, 10.853, 106.7715, h))
    assert state.pose.yaw == pytest.approx(math.pi / 2, abs=1e-6)  # north, not south


def test_localizer_position_and_quality() -> None:
    loc = GnssLocalizer(LocalizationConfig(), max_correction_age_s=1.3)
    s = loc.process(_fix(0.0, 10.8532570333 + 1e-4, 106.7715131967, 90.0))
    assert (s.pose.x, s.pose.y) == pytest.approx((0.0, 11.1195), abs=1e-3)
    assert s.pose.yaw == pytest.approx(0.0)
    assert s.status is LocalizationStatus.OK
    assert loc.process(_fix(0.1, 10.85, 106.77, 90.0, FixQuality.RTK_FLOAT)).status is (
        LocalizationStatus.DEGRADED
    )
    assert loc.process(_fix(0.2, 10.85, 106.77, 90.0, age=2.0)).status is (
        LocalizationStatus.DEGRADED
    )
    assert loc.process(_fix(0.3, 10.85, 106.77, 90.0, FixQuality.NO_FIX)).status is (
        LocalizationStatus.LOST
    )
    stale = loc.with_staleness(10.0)
    assert stale is not None
    assert stale.status is LocalizationStatus.LOST


def test_antenna_offset_moves_base_link_backwards() -> None:
    cfg = LocalizationConfig()
    loc = GnssLocalizer(cfg, antenna=MountConfig(x_m=1.0))
    s = loc.process(_fix(0.0, cfg.origin.lat_deg, cfg.origin.lon_deg, 90.0))  # facing east
    assert (s.pose.x, s.pose.y) == pytest.approx((-1.0, 0.0), abs=1e-9)


def test_pose_history_interpolates() -> None:
    hist = PoseHistory()
    loc = GnssLocalizer(LocalizationConfig(heading_max_rate_deg_s=1e6))
    for i in range(5):
        hist.add(loc.process(_fix(0.1 * i, 10.8532570333, 106.7715131967 + i * 1e-5, 90.0)))
    pose = hist.pose_at(0.15)
    assert pose is not None
    assert pose.x == pytest.approx(1.5 * 1.0918, rel=1e-3)


def test_replay_of_recorded_drive() -> None:
    rows = load_gnss_csv(REPO / "autonomous_car/GPS_node/test.csv")
    assert len(rows) == 1066
    clock = SimClock()
    fixes: BoundedQueue[GnssFix] = BoundedQueue("gnss", 64)
    states: Topic[VehicleState] = Topic("state")
    loc = GnssLocalizer(LocalizationConfig(), max_correction_age_s=1.3)
    replay = GnssReplayModule(rows, fixes)
    ex = SequentialExecutor(clock)
    ex.add_group("autonomy", 10.0).add(replay).add(LocalizationModule(loc, fixes, states))
    seen: list[VehicleState] = []
    last_seq = 0
    while not replay.finished:
        ex.step()
        msg, seq = states.latest_with_seq()
        if msg is not None and seq != last_seq:
            seen.append(msg)
            last_seq = seq
    statuses = {s.status for s in seen}
    assert statuses >= {LocalizationStatus.OK, LocalizationStatus.DEGRADED}
    assert fixes.dropped == 0
    xs = [s.pose.x for s in seen]
    ys = [s.pose.y for s in seen]
    # the drive starts at Khu C heading south (184 deg) and stays on campus
    assert seen[0].pose.yaw == pytest.approx(math.radians(90 - 184.3), abs=0.05)
    assert max(map(abs, xs)) < 300.0
    assert max(map(abs, ys)) < 300.0
    path = sum(math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])) for i in range(len(xs) - 1))
    assert 150.0 < path < 400.0
    assert loc.heading_caps >= 0


class FlakySerial:
    """Serves some lines, then raises like an unplugged USB adapter."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = [ln.encode() + b"\r\n" for ln in lines]
        self.closed = False

    def readline(self) -> bytes:
        if not self.lines:
            raise OSError("device disconnected")
        return self.lines.pop(0)

    def close(self) -> None:
        self.closed = True


def test_serial_service_reconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from rtkad.common.clock import MonotonicClock
    from rtkad.config.schema import GnssConfig
    from rtkad.drivers.gnss import serial_service

    opened: list[FlakySerial] = []

    def fake_open(port: str, baudrate: int, timeout: float) -> FlakySerial:
        ser = FlakySerial([VTG, ybm(10.85, 106.77, 90.0)])
        opened.append(ser)
        return ser

    monkeypatch.setattr(serial_service, "open_serial", fake_open)
    cfg = GnssConfig(port="/dev/fake", reconnect_backoff_min_s=0.01, reconnect_backoff_max_s=0.02)
    out: BoundedQueue[GnssFix] = BoundedQueue("gnss", 16)
    svc = serial_service.GnssSerialService(cfg, out, MonotonicClock())
    stop = threading.Event()
    t = threading.Thread(target=svc.run, args=(stop,))
    t.start()
    deadline = 0
    while out.qsize() < 2 and deadline < 200:
        stop.wait(0.01)
        deadline += 1
    stop.set()
    t.join(2.0)
    assert not t.is_alive()
    assert out.qsize() >= 2
    assert len(opened) >= 2
    assert opened[0].closed
