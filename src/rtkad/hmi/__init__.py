"""Human-machine interaction.

HMI -> Command/Event layer -> System manager. Every input channel (keyboard/CLI, GUI
buttons, voice assistant) only produces :class:`~rtkad.msgs.system.Command` objects on the
bounded ``system/commands`` queue; no control code ever reads a key or a button directly.
Outputs (audio announcements, status text) are driven by ``system/events`` and
``system/status``."""
