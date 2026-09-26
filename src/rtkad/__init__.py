"""rtkad — RTK-GPS based autonomous driving stack (refactored architecture).

Package layout (dependencies point downwards only)::

    app            composition root, CLI, profiles
    hmi / visualization              consume status + debug data, emit Commands
    system         system manager (state machine), safety monitor
    perception  localization  planning  control  routing  mapping
    drivers        GNSS / camera / STM32 I/O (the only code that touches hardware)
    runtime        message bus, executors, module lifecycle
    msgs  config  common             typed messages, validated config, frames/geometry
"""

__version__ = "2.0.0"
