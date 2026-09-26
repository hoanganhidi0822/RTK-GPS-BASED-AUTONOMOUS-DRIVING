"""Physical command -> STM32 protocol units (single place for sign/unit conventions)."""

from __future__ import annotations

import math

from rtkad.config.schema import ActuatorConfig, Rounding
from rtkad.msgs.base import Header
from rtkad.msgs.control import ActuatorCommand, ControlCommand


def to_actuator_command(cmd: ControlCommand, cfg: ActuatorConfig) -> ActuatorCommand:
    """Road-wheel angle [rad, left +] -> integer degrees [right +], saturated; level clamped."""
    deg_right = -math.degrees(cmd.steering_angle_rad)
    steer = int(deg_right) if cfg.rounding is Rounding.TRUNCATE else round(deg_right)
    steer = max(-cfg.max_steer_deg, min(cfg.max_steer_deg, steer))
    level = max(0, min(cfg.max_speed_level, int(cmd.speed_level)))
    return ActuatorCommand(
        Header(cmd.header.stamp, cmd.header.frame_id, cmd.header.seq), steer, level, cmd.brake
    )
