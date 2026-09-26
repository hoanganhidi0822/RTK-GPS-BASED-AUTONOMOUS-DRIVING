"""System module: commands + health -> SafetyStatus + SystemStatus (+ Route, Events)."""

from __future__ import annotations

from rtkad.msgs.control import ActuatorStatus
from rtkad.msgs.localization import VehicleState
from rtkad.msgs.perception import PerceptionResult
from rtkad.msgs.planning import PlannerOutput
from rtkad.msgs.system import Command, SafetyStatus, SystemStatus
from rtkad.runtime.bus import BoundedQueue, Topic
from rtkad.runtime.module import HealthRegistry, Module
from rtkad.system.manager import SystemManager
from rtkad.system.safety import SafetyMonitor


class SystemModule(Module):
    name = "system"

    def __init__(
        self,
        manager: SystemManager,
        safety: SafetyMonitor,
        health: HealthRegistry,
        *,
        commands: BoundedQueue[Command],
        vehicle: Topic[VehicleState],
        perception: Topic[PerceptionResult],
        actuator: Topic[ActuatorStatus],
        planner: Topic[PlannerOutput],
        safety_out: Topic[SafetyStatus],
        status_out: Topic[SystemStatus],
    ) -> None:
        self.manager = manager
        self.safety = safety
        self.health = health
        self.commands = commands
        self.vehicle = vehicle
        self.perception = perception
        self.actuator = actuator
        self.planner = planner
        self.safety_out = safety_out
        self.status_out = status_out

    def step(self, now: float) -> None:
        vehicle = self.vehicle.latest()
        failed = [n for n in self.health.failed_critical() if n != self.name]
        safety = self.safety.evaluate(
            now, vehicle, self.perception.latest(), self.actuator.latest(), failed
        )
        self.safety_out.publish(safety)
        status = self.manager.update(
            now, self.commands.drain(), vehicle, safety, self.planner.latest(), failed
        )
        self.status_out.publish(status)
