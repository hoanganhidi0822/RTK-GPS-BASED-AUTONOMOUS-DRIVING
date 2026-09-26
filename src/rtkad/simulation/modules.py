"""Simulated hardware boundary as executor modules (deterministic on a SimClock)."""

from __future__ import annotations

import math
import random

import numpy as np

from rtkad.common.frames import FrameId, GeoReference, map_to_base_link, yaw_to_heading_deg
from rtkad.common.geometry import SE2, polyline_arc_length, project_to_polyline
from rtkad.config.schema import (
    IntrinsicsConfig,
    SegmentationConfig,
    SimulationConfig,
)
from rtkad.msgs.base import Header
from rtkad.msgs.control import ActuatorCommand, ActuatorStatus
from rtkad.msgs.localization import FixQuality, GnssFix
from rtkad.msgs.perception import (
    CarSide,
    DetectedObject,
    PerceptionResult,
    RoadFollowingMeasurement,
)
from rtkad.msgs.routing import Route
from rtkad.runtime.bus import BoundedQueue, Topic
from rtkad.runtime.module import Module
from rtkad.simulation.vehicle_model import KinematicBicycle
from rtkad.simulation.world import SimWorld

CAMERA_FOV_HALF_RAD = math.radians(55.0)  # horizontal half field of view of the camera
ROAD_PREVIEW_M = 8.0  # distance at which the simulated segmentation measures the road [m]


class VehicleSimModule(Module):
    """Applies the latest actuator command to the vehicle model up to ``now``."""

    name = "sim_vehicle"

    def __init__(
        self,
        world: SimWorld,
        model: KinematicBicycle,
        commands: Topic[ActuatorCommand],
        status_out: Topic[ActuatorStatus],
    ) -> None:
        self.world = world
        self.model = model
        self.commands = commands
        self.status_out = status_out
        self.frames = 0
        self.actuator_connected = True  # tests can simulate a disconnection

    def step(self, now: float) -> None:
        cmd = self.commands.latest()
        steer = 0.0 if cmd is None else -math.radians(cmd.steer_deg)
        level = 0 if cmd is None else cmd.speed_level
        brake = False if cmd is None else cmd.brake
        if now > self.world.truth.t:
            self.world.set_truth(self.model.step(self.world.truth, now, steer, level, brake))
        self.frames += int(cmd is not None)
        self.status_out.publish(
            ActuatorStatus(
                Header(now, FrameId.BASE_LINK),
                self.actuator_connected,
                "sim",
                self.frames,
                0,
                None,
                cmd,
            )
        )


class SimGnssModule(Module):
    name = "sim_gnss"

    def __init__(
        self, world: SimWorld, cfg: SimulationConfig, geo: GeoReference, out: BoundedQueue[GnssFix]
    ) -> None:
        self.world = world
        self.cfg = cfg
        self.geo = geo
        self.out = out
        self.rng = random.Random(cfg.seed)
        self._next = 0.0
        self._seq = 0
        self.enabled = True  # tests can simulate a receiver dropout

    def quality_at(self, t: float) -> FixQuality:
        for w in self.cfg.fix_quality_windows:
            if w.start_s <= t < w.end_s:
                return w.quality
        return FixQuality.RTK_FIXED

    def step(self, now: float) -> None:
        if now + 1e-9 < self._next or not self.enabled:
            return
        self._next = now + 1.0 / self.cfg.gnss_rate_hz
        s = self.world.truth
        n = self.cfg.gnss_position_noise_m
        x = s.x + (self.rng.gauss(0.0, n) if n > 0 else 0.0)
        y = s.y + (self.rng.gauss(0.0, n) if n > 0 else 0.0)
        lat, lon = self.geo.to_wgs84(x, y)
        heading = yaw_to_heading_deg(s.yaw)
        if self.cfg.gnss_heading_noise_deg > 0:
            heading += self.rng.gauss(0.0, self.cfg.gnss_heading_noise_deg)
        self._seq += 1
        self.out.put(
            GnssFix(
                Header(now, FrameId.WGS84, self._seq),
                lat,
                lon,
                heading % 360.0,
                s.v,
                self.quality_at(now),
                30,
                0.5,
            )
        )


class SimPerceptionModule(Module):
    """Ground-truth object list and road-following measurement with capture latency."""

    name = "sim_perception"

    def __init__(
        self,
        world: SimWorld,
        cfg: SimulationConfig,
        intrinsics: IntrinsicsConfig,
        seg: SegmentationConfig,
        route: Topic[Route],
        out: Topic[PerceptionResult],
    ) -> None:
        self.world = world
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.seg = seg
        self.route = route
        self.out = out
        self.rng = random.Random(cfg.seed + 1)
        self._next = 0.0
        self._seq = 0
        self.camera_ok = True  # tests can simulate a camera failure

    def _road(self, capture_t: float) -> RoadFollowingMeasurement | None:
        route = self.route.latest()
        if route is None:
            return None
        truth = self.world.truth_at(capture_t)
        pts = np.asarray(route.points)
        s = polyline_arc_length(pts)
        proj = project_to_polyline(pts, s, (truth.x, truth.y))
        target = proj.s + ROAD_PREVIEW_M
        px = float(np.interp(target, s, pts[:, 0]))
        py = float(np.interp(target, s, pts[:, 1]))
        local = map_to_base_link([[px, py]], SE2(truth.x, truth.y, truth.yaw))[0]
        # pinhole projection of the lane centre at the preview distance (right = +px)
        column = self.intrinsics.cx_px - self.intrinsics.fx_px * float(local[1]) / max(
            float(local[0]), 1.0
        )
        noise = self.cfg.road_following_noise_px
        column += self.rng.gauss(0.0, noise) if noise > 0 else 0.0
        return RoadFollowingMeasurement(
            target_px=column + (self.seg.reference_column_px - self.intrinsics.cx_px),
            reference_px=self.seg.reference_column_px,
            row_px=self.seg.measurement_row_px,
            is_intersection=False,
            car_side=CarSide.NONE,
            road_found=True,
        )

    def step(self, now: float) -> None:
        if now + 1e-9 < self._next:
            return
        self._next = now + 1.0 / self.cfg.perception_rate_hz
        capture = max(0.0, now - self.cfg.perception_latency_s)
        truth = self.world.truth_at(capture)
        objects = []
        pose = SE2(truth.x, truth.y, truth.yaw)
        for a in self.world.actors:
            p = a.position(capture)
            if p is None:
                continue
            bx, by = map_to_base_link([p], pose)[0]
            dist = math.hypot(bx, by)
            if bx <= 0.5 or dist > self.cfg.perception_range_m:
                continue
            if abs(math.atan2(by, bx)) > CAMERA_FOV_HALF_RAD:
                continue
            objects.append(
                DetectedObject(a.object_class, 0.9, float(bx), float(by), float(bx), (0, 0, 1, 1))
            )
        self._seq += 1
        self.out.publish(
            PerceptionResult(
                header=Header(capture, FrameId.BASE_LINK, self._seq),
                frame_seq=self._seq,
                objects=tuple(objects),
                objects_stamp=capture,
                road_following=self._road(capture),
                free_space=None,
                camera_ok=self.camera_ok,
                processing_latency_s=now - capture,
            )
        )
