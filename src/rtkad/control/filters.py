"""Discrete filters parameterised in physical units (independent of the loop rate)."""

from __future__ import annotations

import math


class LowPassFilter:
    """First-order low-pass ``y += (1 - exp(-dt/tau)) * (u - y)``.

    With ``dt = 0.1 s`` and ``tau = -0.1 / ln(alpha)`` this is exactly the prototype's
    ``y = alpha * y + (1 - alpha) * u``, but it stays correct if the loop rate changes.
    """

    def __init__(self, tau_s: float, initial: float = 0.0) -> None:
        if tau_s <= 0.0:
            raise ValueError("tau_s must be > 0")
        self.tau_s = tau_s
        self.value = initial

    def update(self, u: float, dt: float, tau_s: float | None = None) -> float:
        tau = self.tau_s if tau_s is None else tau_s
        if dt <= 0.0:
            return self.value
        alpha = math.exp(-dt / tau)
        self.value = alpha * self.value + (1.0 - alpha) * u
        return self.value

    def reset(self, value: float) -> None:
        self.value = value


class RateLimiter:
    """Limits the rate of change [units/s]."""

    def __init__(self, max_rate: float, initial: float = 0.0) -> None:
        if max_rate <= 0.0:
            raise ValueError("max_rate must be > 0")
        self.max_rate = max_rate
        self.value = initial

    def update(self, u: float, dt: float) -> float:
        step = self.max_rate * max(dt, 0.0)
        self.value += min(max(u - self.value, -step), step)
        return self.value

    def reset(self, value: float) -> None:
        self.value = value
