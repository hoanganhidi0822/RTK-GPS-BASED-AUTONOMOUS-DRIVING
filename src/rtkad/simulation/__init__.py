"""Closed-loop simulation: vehicle model, simulated sensors and scripted actors.

The simulated modules replace exactly the hardware boundary (GNSS fixes in, actuator
commands out, perception results in), so the complete software stack between them runs
unchanged in simulation, replay and on the vehicle."""
