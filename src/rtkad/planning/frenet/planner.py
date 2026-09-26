"""Frenet-frame sampling planner (vectorised).

Algorithm (Werling et al. 2010, as implemented by the prototype):

* lateral motion d(t): quintic polynomials from the current (d, d', d'') to
  (d_target, 0, 0) for every lateral target and horizon T;
* longitudinal motion s(t): quartic polynomials from (s, s', 0) to (v_target, 0) at T;
* every (d_target, T, v_target) combination is converted to Cartesian coordinates along the
  reference line, checked against speed / acceleration / curvature limits and obstacles,
  and the feasible candidate with the lowest cost
  ``k_lat * (k_j*J_d + k_t*T + k_d*d_T^2) + k_lon * (k_j*J_s + k_t*T + k_d*(v_ref - v_T)^2)``
  is selected (ties: the last candidate in the prototype's loop order).

Differences to the prototype (all deliberate, see docs/refactoring_report.md):
the zero lateral offset can be added to the grid; the yaw difference used for the
curvature check is angle-wrapped; candidates reaching past the end of the reference line are
reported as infeasible instead of crashing; everything is computed with numpy broadcasting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from rtkad.config.schema import CollisionConfig, FrenetConfig
from rtkad.planning.collision import CircleCollisionChecker
from rtkad.planning.reference_line import ReferenceLine

FloatArray = NDArray[np.float64]

REJECT_MAX_SPEED = "max_speed"
REJECT_MAX_ACCEL = "max_accel"
REJECT_MAX_CURVATURE = "max_curvature"
REJECT_COLLISION = "collision"
REJECT_OFF_REFERENCE = "beyond_reference_end"


@dataclass(frozen=True, slots=True)
class FrenetStart:
    s: float  # [m]
    s_d: float  # longitudinal speed [m/s]
    d: float  # [m]
    d_d: float  # [m/s]
    d_dd: float  # [m/s^2]


@dataclass(frozen=True, slots=True)
class FrenetPath:
    t: FloatArray
    d: FloatArray
    d_d: FloatArray
    d_dd: FloatArray
    s: FloatArray
    s_d: FloatArray
    s_dd: FloatArray
    x: FloatArray  # truncated at the end of the reference line
    y: FloatArray
    yaw: FloatArray
    ds: FloatArray
    c: FloatArray  # curvature between consecutive points (len(x) - 1)
    cost: float
    lateral_target: float
    horizon: float
    target_speed: float


@dataclass(frozen=True, slots=True)
class FrenetPlanResult:
    best: FrenetPath | None
    num_candidates: int
    num_feasible: int
    rejected: dict[str, int]
    candidates_xy: tuple[FloatArray, ...] = ()
    planning_time_s: float = 0.0
    best_cost: float = float("nan")


def lateral_offsets(cfg: FrenetConfig) -> FloatArray:
    grid: FloatArray = np.arange(
        cfg.lateral_min_m, cfg.lateral_max_m, cfg.lateral_step_m, dtype=np.float64
    )
    if cfg.include_zero_offset and not np.any(np.isclose(grid, 0.0)):
        grid = np.sort(np.append(grid, 0.0))
    return grid


def quintic_coefficients(
    x0: float, v0: float, a0: float, x1: FloatArray, v1: float, a1: float, horizon: float
) -> FloatArray:
    """Coefficients (6, n) of quintics from (x0, v0, a0) to (x1[i], v1, a1) in ``horizon``."""
    t = horizon
    a = np.array(
        [[t**3, t**4, t**5], [3 * t**2, 4 * t**3, 5 * t**4], [6 * t, 12 * t**2, 20 * t**3]]
    )
    c0, c1, c2 = x0, v0, a0 / 2.0
    b = np.vstack(
        (
            x1 - c0 - c1 * t - c2 * t**2,
            np.full_like(x1, v1 - c1 - 2 * c2 * t),
            np.full_like(x1, a1 - 2 * c2),
        )
    )
    c345 = np.linalg.solve(a, b)
    n = len(x1)
    return np.vstack((np.full(n, c0), np.full(n, c1), np.full(n, c2), c345))


def quartic_coefficients(
    x0: float, v0: float, a0: float, v1: FloatArray, a1: float, horizon: float
) -> FloatArray:
    """Coefficients (5, n) of quartics from (x0, v0, a0) to velocity v1[i], accel a1."""
    t = horizon
    a = np.array([[3 * t**2, 4 * t**3], [6 * t, 12 * t**2]])
    c0, c1, c2 = x0, v0, a0 / 2.0
    b = np.vstack((v1 - c1 - 2 * c2 * t, np.full_like(v1, a1 - 2 * c2)))
    c34 = np.linalg.solve(a, b)
    n = len(v1)
    return np.vstack((np.full(n, c0), np.full(n, c1), np.full(n, c2), c34))


Poly4 = tuple[FloatArray, FloatArray, FloatArray, FloatArray]


def _eval_poly(coef: FloatArray, t: FloatArray) -> Poly4:
    """Value and derivatives 1..3 of polynomials ``coef`` (k, n) at times ``t`` -> (n, m)."""
    k = coef.shape[0]
    powers = np.vstack([t**p for p in range(k)])  # (k, m)
    val = coef.T @ powers
    d1 = sum(p * coef[p][:, None] * t[None, :] ** (p - 1) for p in range(1, k))
    d2 = sum(p * (p - 1) * coef[p][:, None] * t[None, :] ** (p - 2) for p in range(2, k))
    d3 = sum(p * (p - 1) * (p - 2) * coef[p][:, None] * t[None, :] ** (p - 3) for p in range(3, k))
    shape = val.shape
    return (
        val,
        np.broadcast_to(d1, shape).astype(np.float64),
        np.broadcast_to(d2, shape).astype(np.float64),
        np.broadcast_to(d3, shape).astype(np.float64),
    )


@dataclass
class _Block:
    """All candidates of one horizon T: shape (n_d, n_v, n_t)."""

    horizon: float
    t: FloatArray
    d: Poly4  # value, 1st, 2nd, 3rd derivative, each (n_d, n_t)
    s: Poly4  # value, 1st, 2nd, 3rd derivative, each (n_v, n_t)
    x: FloatArray = field(default_factory=lambda: np.zeros(0))
    y: FloatArray = field(default_factory=lambda: np.zeros(0))
    n_valid: NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    cost: FloatArray = field(default_factory=lambda: np.zeros(0))


class FrenetPlanner:
    def __init__(self, cfg: FrenetConfig, collision: CollisionConfig) -> None:
        self.cfg = cfg
        self.checker = CircleCollisionChecker(collision)
        self.d_targets = lateral_offsets(cfg)
        self.horizons: FloatArray = np.arange(
            cfg.min_horizon_s, cfg.max_horizon_s, cfg.dt_s, dtype=np.float64
        )
        n = cfg.target_speed_samples
        step = cfg.target_speed_step_mps
        self.v_targets: FloatArray = np.arange(
            cfg.target_speed_mps - step * n, cfg.target_speed_mps + step * n, step, dtype=np.float64
        )
        if len(self.v_targets) == 0:
            self.v_targets = np.array([cfg.target_speed_mps], dtype=np.float64)

    @property
    def num_candidates(self) -> int:
        return len(self.d_targets) * len(self.horizons) * len(self.v_targets)

    def plan(
        self, ref: ReferenceLine, start: FrenetStart, obstacles_xy: FloatArray
    ) -> FrenetPlanResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        blocks = [self._block(ref, start, float(h)) for h in self.horizons]
        n_d, n_v, n_h = len(self.d_targets), len(self.v_targets), len(self.horizons)

        rejected = {
            REJECT_OFF_REFERENCE: 0,
            REJECT_MAX_SPEED: 0,
            REJECT_MAX_ACCEL: 0,
            REJECT_MAX_CURVATURE: 0,
            REJECT_COLLISION: 0,
        }
        costs = np.full((n_d, n_h, n_v), np.inf)
        feasible = np.zeros((n_d, n_h, n_v), dtype=bool)
        for k, b in enumerate(blocks):
            _, s_d, s_dd, _ = b.s
            speed_bad = np.any(s_d > cfg.max_speed_mps, axis=1)  # (n_v,)
            accel_bad = np.any(np.abs(s_dd) > cfg.max_accel_mps2, axis=1)
            yaw, ds = _yaw_ds(b.x, b.y)
            with np.errstate(invalid="ignore", divide="ignore"):
                dyaw = np.diff(yaw, axis=-1)
                dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
                curv = dyaw / ds[..., :-1]
            idx = np.arange(curv.shape[-1])
            in_path = idx[None, None, :] < (b.n_valid[..., None] - 1)
            curv_bad = np.any(
                in_path & (np.abs(np.nan_to_num(curv)) > cfg.max_curvature_1pm), axis=-1
            )
            short = b.n_valid < 2
            collide = self.checker.collides(b.x, b.y, b.n_valid, obstacles_xy)
            for i_v in range(n_v):
                for i_d in range(n_d):
                    if short[i_d, i_v]:
                        rejected[REJECT_OFF_REFERENCE] += 1
                    elif speed_bad[i_v]:
                        rejected[REJECT_MAX_SPEED] += 1
                    elif accel_bad[i_v]:
                        rejected[REJECT_MAX_ACCEL] += 1
                    elif curv_bad[i_d, i_v]:
                        rejected[REJECT_MAX_CURVATURE] += 1
                    elif collide[i_d, i_v]:
                        rejected[REJECT_COLLISION] += 1
                    else:
                        feasible[i_d, k, i_v] = True
                    costs[i_d, k, i_v] = b.cost[i_d, i_v]

        flat_cost = np.where(feasible, costs, np.inf).reshape(-1)  # prototype loop order
        best = None
        best_cost = float("nan")
        if np.any(np.isfinite(flat_cost)):
            m = flat_cost.min()
            flat = int(np.flatnonzero(flat_cost == m)[-1])  # prototype: last minimum wins
            best_idx = np.unravel_index(flat, (n_d, n_h, n_v))
            best = self._extract(
                blocks[int(best_idx[1])], int(best_idx[0]), int(best_idx[2]), float(m)
            )
            best_cost = float(m)

        candidates: list[FloatArray] = []
        order = sorted(
            (not feasible[i_d, k, i_v], i_d, k, i_v)
            for i_d in range(n_d)
            for k in range(n_h)
            for i_v in range(n_v)
        )
        for _, i_d, k, i_v in order[: cfg.debug_max_candidates]:
            b = blocks[k]
            n = int(b.n_valid[i_d, i_v])
            candidates.append(np.column_stack((b.x[i_d, i_v, :n], b.y[i_d, i_v, :n])))

        return FrenetPlanResult(
            best,
            n_d * n_h * n_v,
            int(feasible.sum()),
            {k: v for k, v in rejected.items() if v},
            tuple(candidates),
            time.perf_counter() - t0,
            best_cost,
        )

    def _block(self, ref: ReferenceLine, st: FrenetStart, horizon: float) -> _Block:
        cfg = self.cfg
        t: FloatArray = np.arange(0.0, horizon, cfg.dt_s, dtype=np.float64)
        lat = _eval_poly(
            quintic_coefficients(st.d, st.d_d, st.d_dd, self.d_targets, 0.0, 0.0, horizon), t
        )
        lon = _eval_poly(quartic_coefficients(st.s, st.s_d, 0.0, self.v_targets, 0.0, horizon), t)
        d, _, _, d_ddd = lat
        s, s_d, _, s_ddd = lon
        # broadcast (n_d, 1, n_t) with (1, n_v, n_t)
        x, y = ref.frenet_to_cartesian(s[None, :, :], d[:, None, :])
        finite = np.isfinite(x) & np.isfinite(y)
        # prototype: a path stops at the first point beyond the reference line
        n_valid = np.where(finite.all(axis=-1), finite.shape[-1], np.argmin(finite, axis=-1))
        jp = np.sum(d_ddd**2, axis=1)  # (n_d,)
        js = np.sum(s_ddd**2, axis=1)  # (n_v,)
        dv = (cfg.target_speed_mps - s_d[:, -1]) ** 2  # (n_v,)
        cd = cfg.k_jerk * jp + cfg.k_time * horizon + cfg.k_deviation * d[:, -1] ** 2
        cv = cfg.k_jerk * js + cfg.k_time * horizon + cfg.k_deviation * dv
        cost = cfg.k_lateral * cd[:, None] + cfg.k_longitudinal * cv[None, :]
        return _Block(horizon, t, lat, lon, x, y, n_valid.astype(np.intp), cost)

    def _extract(self, b: _Block, i_d: int, i_v: int, cost: float) -> FrenetPath:
        n = int(b.n_valid[i_d, i_v])
        x = b.x[i_d, i_v, :n].copy()
        y = b.y[i_d, i_v, :n].copy()
        yaw, ds = _yaw_ds(x, y)
        dyaw = (np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi
        c = dyaw / ds[:-1]
        d, d_d, d_dd, _ = b.d
        s, s_d, s_dd, _ = b.s
        return FrenetPath(
            t=b.t.copy(),
            d=d[i_d].copy(),
            d_d=d_d[i_d].copy(),
            d_dd=d_dd[i_d].copy(),
            s=s[i_v].copy(),
            s_d=s_d[i_v].copy(),
            s_dd=s_dd[i_v].copy(),
            x=x,
            y=y,
            yaw=yaw,
            ds=ds,
            c=c,
            cost=cost,
            lateral_target=float(self.d_targets[i_d]),
            horizon=b.horizon,
            target_speed=float(self.v_targets[i_v]),
        )


def _yaw_ds(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Per-point heading and segment length along the last axis (last value repeated)."""
    dx = np.diff(x, axis=-1)
    dy = np.diff(y, axis=-1)
    yaw = np.arctan2(dy, dx)
    ds = np.hypot(dx, dy)
    if yaw.shape[-1] == 0:
        return np.zeros_like(x), np.zeros_like(x)
    return (
        np.concatenate((yaw, yaw[..., -1:]), axis=-1),
        np.concatenate((ds, ds[..., -1:]), axis=-1),
    )
