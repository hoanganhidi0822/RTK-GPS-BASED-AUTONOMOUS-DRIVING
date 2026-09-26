"""Planar geometry utilities (SI units: metres, radians).

Angles are normalised to ``(-pi, pi]``. Poses are ``(x, y, yaw)`` of a *child* frame
expressed in a *parent* frame; see :mod:`rtkad.common.frames` for the frame conventions.
All functions accept scalars or numpy arrays where noted and are free of side effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * math.pi


@overload
def normalize_angle(angle: float) -> float: ...


@overload
def normalize_angle(angle: FloatArray) -> FloatArray: ...


def normalize_angle(angle: float | FloatArray) -> float | FloatArray:
    """Wrap an angle [rad] (or array of angles) to ``(-pi, pi]``."""
    if isinstance(angle, np.ndarray):
        wrapped = np.mod(angle + math.pi, TWO_PI) - math.pi
        wrapped[wrapped == -math.pi] = math.pi
        return wrapped
    a = math.fmod(float(angle) + math.pi, TWO_PI)
    if a < 0.0:
        a += TWO_PI
    a -= math.pi
    return math.pi if a == -math.pi else a


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference ``a - b`` [rad] in ``(-pi, pi]``."""
    return normalize_angle(a - b)


def circular_mean(angles: ArrayLike) -> float:
    """Mean direction [rad] of a set of angles [rad] (robust to the +-pi wrap)."""
    arr = np.asarray(angles, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("circular_mean of an empty sequence")
    return float(math.atan2(float(np.sin(arr).mean()), float(np.cos(arr).mean())))


@dataclass(frozen=True, slots=True)
class SE2:
    """Rigid 2D transform ``T_parent_child``: maps child-frame points into the parent frame."""

    x: float
    y: float
    yaw: float

    def inverse(self) -> SE2:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return SE2(-(c * self.x + s * self.y), -(-s * self.x + c * self.y), -self.yaw)

    def compose(self, other: SE2) -> SE2:
        """``self * other``: ``T_a_c = T_a_b * T_b_c``."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return SE2(
            self.x + c * other.x - s * other.y,
            self.y + s * other.x + c * other.y,
            normalize_angle(self.yaw + other.yaw),
        )

    def apply(self, points: ArrayLike) -> FloatArray:
        """Transform an ``(N, 2)`` (or ``(2,)``) array of child-frame points into the parent."""
        pts = np.asarray(points, dtype=np.float64)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rot = np.array([[c, -s], [s, c]])
        out: FloatArray = pts @ rot.T + np.array([self.x, self.y])
        return out


def polyline_arc_length(xy: ArrayLike) -> FloatArray:
    """Cumulative arc length [m] of an ``(N, 2)`` polyline, starting at 0."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0)
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    return np.concatenate(([0.0], np.cumsum(seg)))


def polyline_headings(xy: ArrayLike) -> FloatArray:
    """Heading [rad] of each vertex (forward difference, last vertex repeats)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros(len(pts))
    d = np.diff(pts, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    return np.concatenate((yaw, yaw[-1:]))


def remove_consecutive_duplicates(xy: ArrayLike, min_spacing: float = 1e-3) -> FloatArray:
    """Drop vertices closer than ``min_spacing`` [m] to the previously kept vertex."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 2)
    keep = [0]
    for i in range(1, len(pts)):
        if math.hypot(*(pts[i] - pts[keep[-1]])) >= min_spacing:
            keep.append(i)
    return pts[keep]


@dataclass(frozen=True, slots=True)
class PolylineProjection:
    """Projection of a point onto a polyline."""

    s: float  # arc length of the projected point along the polyline [m]
    lateral: float  # signed offset of the point, positive = left of travel direction [m]
    segment_index: int  # index i of segment (i, i+1)
    x: float  # projected point [m]
    y: float  # projected point [m]
    heading: float  # heading of the segment [rad]

    @property
    def distance(self) -> float:
        return abs(self.lateral)


def project_to_polyline(
    xy: FloatArray,
    s_vertices: FloatArray,
    point: tuple[float, float],
    *,
    s_hint: float | None = None,
    window: float | None = None,
) -> PolylineProjection:
    """Orthogonally project ``point`` onto the polyline ``xy`` (vectorised).

    If ``s_hint`` and ``window`` are given, only segments overlapping
    ``[s_hint - window, s_hint + window]`` are searched. This is what makes the Frenet state
    estimate stable on loops and self-approaching routes (the legacy code searched globally).
    """
    n = len(xy)
    if n < 2:
        raise ValueError("polyline needs at least two vertices")
    start = xy[:-1]
    seg = xy[1:] - start
    if s_hint is not None and window is not None:
        mask = (s_vertices[1:] >= s_hint - window) & (s_vertices[:-1] <= s_hint + window)
        if not np.any(mask):
            mask[:] = True
    else:
        mask = np.ones(n - 1, dtype=bool)
    idx = np.flatnonzero(mask)
    st = start[idx]
    sg = seg[idx]
    seg_len2 = np.einsum("ij,ij->i", sg, sg)
    p = np.array(point, dtype=np.float64)
    rel = p - st
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg_len2 > 0.0, np.einsum("ij,ij->i", rel, sg) / seg_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = st + sg * t[:, None]
    d2 = np.einsum("ij,ij->i", proj - p, proj - p)
    k = int(np.argmin(d2))
    i = int(idx[k])
    seg_len = math.sqrt(float(seg_len2[k]))
    heading = math.atan2(float(sg[k, 1]), float(sg[k, 0]))
    px, py = float(proj[k, 0]), float(proj[k, 1])
    cross = math.cos(heading) * (p[1] - py) - math.sin(heading) * (p[0] - px)
    lateral = math.copysign(math.sqrt(float(d2[k])), cross) if d2[k] > 0.0 else 0.0
    s = float(s_vertices[i]) + float(t[k]) * seg_len
    return PolylineProjection(s, lateral, i, px, py, heading)


def interpolate_polyline(xy: FloatArray, s_vertices: FloatArray, s: float) -> tuple[float, float]:
    """Point [m] at arc length ``s`` (clamped to the polyline)."""
    s_c = min(max(s, float(s_vertices[0])), float(s_vertices[-1]))
    return float(np.interp(s_c, s_vertices, xy[:, 0])), float(np.interp(s_c, s_vertices, xy[:, 1]))


def segment_circle_intersection(
    p0: tuple[float, float], p1: tuple[float, float], center: tuple[float, float], radius: float
) -> list[float]:
    """Parameters ``t`` in ``[0, 1]`` where segment ``p0->p1`` crosses the circle (sorted)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    fx, fy = p0[0] - center[0], p0[1] - center[1]
    a = dx * dx + dy * dy
    if a == 0.0:
        return []
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    sq = math.sqrt(disc)
    roots = sorted({(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)})
    return [t for t in roots if 0.0 <= t <= 1.0]


def discrete_curvature(xy: FloatArray) -> FloatArray:
    """Signed curvature [1/m] at each vertex from the circumscribed circle of 3 points."""
    n = len(xy)
    k = np.zeros(n)
    if n < 3:
        return k
    a = xy[:-2]
    b = xy[1:-1]
    c = xy[2:]
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ca = np.hypot(*(a - c).T)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    denom = ab * bc * ca
    with np.errstate(divide="ignore", invalid="ignore"):
        kk = np.where(denom > 1e-12, 2.0 * cross / denom, 0.0)
    k[1:-1] = kk
    k[0] = k[1]
    k[-1] = k[-2]
    return k
