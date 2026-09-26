"""Simulated world: the vehicle truth plus scripted actors."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from rtkad.config.schema import SimObstacleConfig
from rtkad.mapping.model import HDMap
from rtkad.msgs.perception import ObjectClass
from rtkad.simulation.vehicle_model import VehicleTruth

HISTORY_S = 3.0  # truth history kept for delayed sensor models [s]


@dataclass(frozen=True, slots=True)
class Actor:
    object_class: ObjectClass
    x0: float
    y0: float
    vx: float
    vy: float
    appear_s: float
    disappear_s: float | None

    def position(self, t: float) -> tuple[float, float] | None:
        if t < self.appear_s or (self.disappear_s is not None and t > self.disappear_s):
            return None
        dt = t - self.appear_s
        return self.x0 + self.vx * dt, self.y0 + self.vy * dt


def actors_from_config(cfgs: tuple[SimObstacleConfig, ...], hd_map: HDMap | None) -> list[Actor]:
    actors = []
    for c in cfgs:
        x, y, vx, vy = c.x_m, c.y_m, c.vx_mps, c.vy_mps
        if c.lane_id is not None:
            if hd_map is None or c.lane_id not in hd_map.lanes:
                raise ValueError(f"simulated obstacle references unknown lane {c.lane_id}")
            lane = hd_map.lanes[c.lane_id]
            px, py = lane.point_at(c.x_m)
            h = lane.heading_at(c.x_m)
            x, y = px - math.sin(h) * c.y_m, py + math.cos(h) * c.y_m
            # velocities are given in the lane frame (along, left)
            vx, vy = (
                c.vx_mps * math.cos(h) - c.vy_mps * math.sin(h),
                c.vx_mps * math.sin(h) + c.vy_mps * math.cos(h),
            )
        actors.append(Actor(c.object_class, x, y, vx, vy, c.appear_s, c.disappear_s))
    return actors


class SimWorld:
    def __init__(self, truth: VehicleTruth, actors: list[Actor], body_length_m: float) -> None:
        self.truth = truth
        self.actors = actors
        self.body_length_m = body_length_m  # vehicle axis from the reference point forward
        self.history: deque[VehicleTruth] = deque()
        self.history.append(truth)
        # closest approach of any actor to the vehicle centre line segment [m]
        self.min_actor_distance = math.inf

    def set_truth(self, truth: VehicleTruth) -> None:
        self.truth = truth
        self.history.append(truth)
        while self.history and truth.t - self.history[0].t > HISTORY_S:
            self.history.popleft()
        cx, cy = math.cos(truth.yaw), math.sin(truth.yaw)
        for a in self.actors:
            p = a.position(truth.t)
            if p is None:
                continue
            along = min(max((p[0] - truth.x) * cx + (p[1] - truth.y) * cy, 0.0), self.body_length_m)
            qx, qy = truth.x + along * cx, truth.y + along * cy
            self.min_actor_distance = min(self.min_actor_distance, math.hypot(p[0] - qx, p[1] - qy))

    def truth_at(self, t: float) -> VehicleTruth:
        best = self.history[0]
        for s in self.history:
            if s.t <= t:
                best = s
        return best
