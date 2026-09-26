"""Text command grammar shared by the keyboard HMI, the GUI and tests."""

from __future__ import annotations

from rtkad.msgs.system import Command, CommandType

HELP = """commands:
  goto <destination>   set destination (e.g. goto khu_d)
  start | stop         engage / disengage autonomous driving
  pause | resume       hold the vehicle / continue
  estop | reset        emergency stop (latched) / reset it
  mode auto|manual     auto-engage when a route is ready, or wait for 'start'
  park <slot>          request a parking slot (reported as unsupported)
  quit                 shut the stack down"""

_SIMPLE = {
    "start": CommandType.START_AUTONOMOUS,
    "stop": CommandType.STOP_AUTONOMOUS,
    "pause": CommandType.PAUSE,
    "resume": CommandType.RESUME,
    "estop": CommandType.EMERGENCY_STOP,
    "e": CommandType.EMERGENCY_STOP,
    "reset": CommandType.RESET_EMERGENCY,
    "quit": CommandType.SHUTDOWN,
    "exit": CommandType.SHUTDOWN,
}


def parse_command(text: str, source: str, now: float) -> Command | None:
    """Parse one line; returns None for empty/unknown input."""
    parts = text.strip().split()
    if not parts:
        return None
    word = parts[0].lower()
    if word in _SIMPLE and len(parts) == 1:
        return Command(_SIMPLE[word], now, source)
    if word in ("goto", "go", "dest") and len(parts) == 2:
        return Command(CommandType.SET_DESTINATION, now, source, destination=parts[1])
    if word == "mode" and len(parts) == 2 and parts[1] in ("auto", "manual"):
        return Command(CommandType.CHANGE_MODE, now, source, mode=f"{parts[1]}_engage")
    if word == "park" and len(parts) == 2:
        return Command(CommandType.SET_PARKING_TARGET, now, source, parking_slot=parts[1])
    return None
