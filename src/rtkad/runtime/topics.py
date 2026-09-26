"""Channel catalogue: the complete data-flow contract of the stack in one place.

=========================  =================  ===================================  ==========
channel                    kind               producer -> consumers                rate
=========================  =================  ===================================  ==========
gnss/fix                   queue (drop old)   GNSS driver / sim / replay -> loc.   ~10 Hz
localization/state         topic              localization -> all                  10 Hz
camera/frame               topic              camera driver -> perception          30-60 Hz
perception/result          topic              perception -> planning, control, UI  ~10 Hz
routing/route              topic              system manager -> planning, UI       on demand
planning/output            topic              planning -> control, system, UI      10 Hz
control/command            topic              control -> actuation, UI             10 Hz
actuator/command           topic              control -> STM32 driver / sim        10 Hz
actuator/status            topic              STM32 driver / sim -> safety, UI     20 Hz
system/status              topic              system manager -> all                10 Hz
system/safety              topic              safety monitor -> system, planning   10 Hz
system/commands            queue (drop old)   HMI adapters -> system manager       events
system/events              broadcast          any -> audio, UI, log                events
=========================  =================  ===================================  ==========
"""

from __future__ import annotations

from rtkad.msgs.control import ActuatorCommand, ActuatorStatus, ControlCommand
from rtkad.msgs.localization import GnssFix, VehicleState
from rtkad.msgs.perception import CameraFrame, PerceptionResult
from rtkad.msgs.planning import PlannerOutput
from rtkad.msgs.routing import Route
from rtkad.msgs.system import Command, Event, SafetyStatus, SystemStatus
from rtkad.runtime.bus import TopicKey

GNSS_FIX = TopicKey("gnss/fix", GnssFix)
VEHICLE_STATE = TopicKey("localization/state", VehicleState)
CAMERA_FRAME = TopicKey("camera/frame", CameraFrame)
PERCEPTION = TopicKey("perception/result", PerceptionResult)
ROUTE = TopicKey("routing/route", Route)
PLANNER_OUTPUT = TopicKey("planning/output", PlannerOutput)
CONTROL_COMMAND = TopicKey("control/command", ControlCommand)
ACTUATOR_COMMAND = TopicKey("actuator/command", ActuatorCommand)
ACTUATOR_STATUS = TopicKey("actuator/status", ActuatorStatus)
SYSTEM_STATUS = TopicKey("system/status", SystemStatus)
SAFETY_STATUS = TopicKey("system/safety", SafetyStatus)
COMMANDS = TopicKey("system/commands", Command)
EVENTS = TopicKey("system/events", Event)
