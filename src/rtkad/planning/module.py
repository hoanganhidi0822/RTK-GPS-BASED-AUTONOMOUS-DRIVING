"""Planning module: bus I/O around :class:`~rtkad.planning.motion_planner.MotionPlanner`."""

from __future__ import annotations

from rtkad.common.log import Throttle, get_logger
from rtkad.common.metrics import MetricsRegistry
from rtkad.msgs.localization import VehicleState
from rtkad.msgs.perception import PerceptionResult
from rtkad.msgs.planning import PlannerOutput, PlannerStatus
from rtkad.msgs.routing import Route
from rtkad.msgs.system import SystemStatus
from rtkad.planning.motion_planner import MotionPlanner, PlannerInput
from rtkad.runtime.bus import Topic
from rtkad.runtime.module import Module

log = get_logger(__name__)


class PlanningModule(Module):
    name = "planning"

    def __init__(
        self,
        planner: MotionPlanner,
        *,
        vehicle: Topic[VehicleState],
        route: Topic[Route],
        perception: Topic[PerceptionResult],
        system: Topic[SystemStatus],
        out: Topic[PlannerOutput],
        localization_timeout_s: float,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.planner = planner
        self.vehicle = vehicle
        self.route = route
        self.perception = perception
        self.system = system
        self.out = out
        self.localization_timeout_s = localization_timeout_s
        self.metrics = metrics or MetricsRegistry()
        self._last_status: PlannerStatus | None = None
        self._throttle = Throttle(2.0)

    def _engaged(self) -> bool:
        status = self.system.latest()
        return status is not None and status.state.engaged

    def step(self, now: float) -> None:
        route, route_seq = self.route.latest_with_seq()
        output = self.planner.plan(
            PlannerInput(
                now=now,
                vehicle=self.vehicle.latest(),
                route=route,
                route_seq=route_seq,
                perception=self.perception.latest(),
                system=self.system.latest(),
                localization_timeout_s=self.localization_timeout_s,
            )
        )
        self.out.publish(output)
        self.metrics.observe("planning.cycle", output.debug.planning_time_s)
        if output.status is not self._last_status:
            if output.status in (PlannerStatus.OK, PlannerStatus.DISABLED) or (
                output.status is PlannerStatus.NO_ROUTE and not self._engaged()
            ):
                # expected while idle / waiting for a destination
                log.info("planner status -> %s", output.status.value)
            else:
                log.warning(
                    "planner status -> %s (%s)", output.status.value, output.debug.rejected or "-"
                )
            self._last_status = output.status
        elif output.status is PlannerStatus.NO_FEASIBLE_CANDIDATE and self._throttle.ready()[0]:
            log.warning(
                "still no feasible candidate (%d cycles): %s",
                output.consecutive_failures,
                output.debug.rejected,
            )
