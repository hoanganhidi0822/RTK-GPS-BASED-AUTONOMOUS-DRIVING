"""Simulation wiring (profile ``sim``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rtkad.common.frames import GeoReference
from rtkad.msgs.localization import GnssFix
from rtkad.runtime import topics
from rtkad.runtime.bus import BoundedQueue
from rtkad.runtime.executor import TaskGroup
from rtkad.simulation.modules import SimGnssModule, SimPerceptionModule, VehicleSimModule
from rtkad.simulation.vehicle_model import KinematicBicycle, VehicleTruth
from rtkad.simulation.world import SimWorld, actors_from_config

if TYPE_CHECKING:
    from rtkad.app.stack import Stack


@dataclass
class SimHandles:
    world: SimWorld
    vehicle: VehicleSimModule
    gnss: SimGnssModule
    perception: SimPerceptionModule


def initial_truth(stack: Stack) -> VehicleTruth:
    sc = stack.cfg.simulation
    yaw_offset = math.radians(sc.start_yaw_offset_deg)
    if stack.hd_map is not None and sc.start_lane is not None:
        lane = stack.hd_map.lanes[sc.start_lane]
        x, y = lane.point_at(sc.start_s_m)
        h = lane.heading_at(sc.start_s_m)
        x, y = x - math.sin(h) * sc.start_lateral_m, y + math.cos(h) * sc.start_lateral_m
        return VehicleTruth(stack.clock.now(), x, y, h + yaw_offset, 0.0, 0.0)
    return VehicleTruth(stack.clock.now(), 0.0, 0.0, yaw_offset, 0.0, 0.0)


def add_simulation(
    stack: Stack, group: TaskGroup, gnss_q: BoundedQueue[GnssFix], geo: GeoReference
) -> SimHandles:
    cfg = stack.cfg
    body = cfg.vehicle.length_m - cfg.vehicle.rear_overhang_m
    world = SimWorld(
        initial_truth(stack), actors_from_config(cfg.simulation.obstacles, stack.hd_map), body
    )
    model = KinematicBicycle(
        cfg.simulation, cfg.vehicle.wheelbase_m, math.radians(cfg.actuator.max_steer_deg)
    )
    vehicle = VehicleSimModule(
        world,
        model,
        stack.bus.topic(topics.ACTUATOR_COMMAND),
        stack.bus.topic(topics.ACTUATOR_STATUS),
    )
    gnss = SimGnssModule(world, cfg.simulation, geo, gnss_q)
    perception = SimPerceptionModule(
        world,
        cfg.simulation,
        cfg.perception.intrinsics,
        cfg.perception.segmentation,
        stack.bus.topic(topics.ROUTE),
        stack.bus.topic(topics.PERCEPTION),
    )
    group.add(vehicle).add(gnss).add(perception)
    return SimHandles(world, vehicle, gnss, perception)
