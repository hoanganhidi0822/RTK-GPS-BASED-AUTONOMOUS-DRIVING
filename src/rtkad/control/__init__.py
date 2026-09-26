"""Vehicle control: lateral (pure pursuit / road-following PID), longitudinal (speed-level
regulator), command shaping and actuator mapping. The controller only consumes the planner
output, the vehicle state and the road-following measurement through typed messages."""
