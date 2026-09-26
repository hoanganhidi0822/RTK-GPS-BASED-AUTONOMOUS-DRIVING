"""Natural cubic splines (vectorised).

Same interpolant as the prototype's ``cubic_spline_planner`` (natural boundary conditions,
2D curve parameterised by cumulative chord length), but

* the tridiagonal system is solved in O(n) instead of a dense O(n^3) ``np.linalg.solve``;
* evaluation accepts numpy arrays (one ``searchsorted`` instead of a Python loop);
* queries outside the domain return ``nan`` instead of ``None``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _solve_tridiagonal(
    lower: FloatArray, diag: FloatArray, upper: FloatArray, rhs: FloatArray
) -> FloatArray:
    """Thomas algorithm for a diagonally dominant tridiagonal system."""
    n = len(diag)
    c = np.zeros(n)
    d = np.zeros(n)
    c[0] = upper[0] / diag[0] if n > 1 else 0.0
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * c[i - 1]
        c[i] = upper[i] / denom if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom
    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


class CubicSpline1D:
    """y(x) natural cubic spline; ``x`` must be strictly increasing."""

    def __init__(self, x: ArrayLike, y: ArrayLike) -> None:
        self.x = np.asarray(x, dtype=np.float64)
        self.a = np.asarray(y, dtype=np.float64)
        n = len(self.x)
        if n < 2 or len(self.a) != n:
            raise ValueError("spline needs >= 2 matching samples")
        h = np.diff(self.x)
        if np.any(h <= 0.0):
            raise ValueError("spline abscissae must be strictly increasing")
        # natural spline: c_0 = c_{n-1} = 0, interior rows 2 (h_{i-1} + h_i)
        diag = np.ones(n)
        lower = np.zeros(n - 1)
        upper = np.zeros(n - 1)
        rhs = np.zeros(n)
        if n > 2:
            diag[1:-1] = 2.0 * (h[:-1] + h[1:])
            lower[:-1] = h[:-1]
            upper[1:] = h[1:]
            rhs[1:-1] = (
                3.0 * (self.a[2:] - self.a[1:-1]) / h[1:]
                - 3.0 * (self.a[1:-1] - self.a[:-2]) / h[:-1]
            )
        self.c = _solve_tridiagonal(lower, diag, upper, rhs)
        self.d = (self.c[1:] - self.c[:-1]) / (3.0 * h)
        self.b = (self.a[1:] - self.a[:-1]) / h - h * (self.c[1:] + 2.0 * self.c[:-1]) / 3.0

    def _index(self, t: FloatArray) -> tuple[NDArray[np.intp], FloatArray, NDArray[np.bool_]]:
        valid = (t >= self.x[0]) & (t <= self.x[-1])
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, len(self.x) - 2)
        return i, t - self.x[i], valid

    def __call__(self, t: ArrayLike) -> FloatArray:
        tt = np.asarray(t, dtype=np.float64)
        i, dx, valid = self._index(tt)
        out = self.a[i] + self.b[i] * dx + self.c[i] * dx**2 + self.d[i] * dx**3
        return np.where(valid, out, np.nan)

    def derivative(self, t: ArrayLike) -> FloatArray:
        tt = np.asarray(t, dtype=np.float64)
        i, dx, valid = self._index(tt)
        out = self.b[i] + 2.0 * self.c[i] * dx + 3.0 * self.d[i] * dx**2
        return np.where(valid, out, np.nan)

    def second_derivative(self, t: ArrayLike) -> FloatArray:
        tt = np.asarray(t, dtype=np.float64)
        i, dx, valid = self._index(tt)
        out = 2.0 * self.c[i] + 6.0 * self.d[i] * dx
        return np.where(valid, out, np.nan)


class CubicSpline2D:
    """Planar curve (x(s), y(s)) parameterised by cumulative chord length ``s`` [m]."""

    def __init__(self, x: ArrayLike, y: ArrayLike) -> None:
        xs = np.asarray(x, dtype=np.float64)
        ys = np.asarray(y, dtype=np.float64)
        ds = np.hypot(np.diff(xs), np.diff(ys))
        if np.any(ds <= 0.0):
            raise ValueError("consecutive reference points must be distinct")
        self.s = np.concatenate(([0.0], np.cumsum(ds)))
        self.sx = CubicSpline1D(self.s, xs)
        self.sy = CubicSpline1D(self.s, ys)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def position(self, s: ArrayLike) -> tuple[FloatArray, FloatArray]:
        return self.sx(s), self.sy(s)

    def yaw(self, s: ArrayLike) -> FloatArray:
        return np.arctan2(self.sy.derivative(s), self.sx.derivative(s))

    def curvature(self, s: ArrayLike) -> FloatArray:
        dx, dy = self.sx.derivative(s), self.sy.derivative(s)
        ddx, ddy = self.sx.second_derivative(s), self.sy.second_derivative(s)
        out: FloatArray = (ddy * dx - ddx * dy) / (dx**2 + dy**2)
        return out
