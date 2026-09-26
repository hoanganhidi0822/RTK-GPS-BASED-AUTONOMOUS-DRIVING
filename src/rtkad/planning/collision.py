"""Collision checking of candidate paths against point obstacles (vectorised)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rtkad.config.schema import CollisionConfig

FloatArray = NDArray[np.float64]


class CircleCollisionChecker:
    """A candidate collides if any of its points lies within ``robot_radius_m`` of an
    obstacle point.

    As in the prototype, the first ``ignore_near_fraction`` of every candidate is not
    checked (the vehicle cannot swerve there anyway; pedestrians close to the vehicle are
    handled by the yield-stop logic of the behaviour layer). This is a known limitation —
    see docs/refactoring_report.md (finding C7).
    """

    def __init__(self, cfg: CollisionConfig) -> None:
        self.radius = cfg.robot_radius_m
        self.ignore_near_fraction = cfg.ignore_near_fraction

    def collides(
        self,
        x: FloatArray,
        y: FloatArray,
        n_valid: NDArray[np.intp],
        obstacles_xy: FloatArray,
    ) -> NDArray[np.bool_]:
        """``x, y``: (..., n_t) candidate points (NaN beyond ``n_valid``);
        ``obstacles_xy``: (n_o, 2). Returns a boolean array of shape ``x.shape[:-1]``."""
        batch = x.shape[:-1]
        if len(obstacles_xy) == 0:
            return np.zeros(batch, dtype=bool)
        obs = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
        dx = x[..., :, None] - obs[:, 0]
        dy = y[..., :, None] - obs[:, 1]
        with np.errstate(invalid="ignore"):
            hit = (dx * dx + dy * dy <= self.radius**2).any(axis=-1)  # (..., n_t)
        idx = np.arange(x.shape[-1])
        first = (n_valid * self.ignore_near_fraction).astype(np.intp)
        if self.ignore_near_fraction == 0.25:
            first = n_valid // 4  # exact prototype integer division
        checked = (idx >= first[..., None]) & (idx < n_valid[..., None])
        out: NDArray[np.bool_] = np.any(hit & checked, axis=-1)
        return out
