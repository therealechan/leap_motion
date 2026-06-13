#!/usr/bin/env python3
"""Pure geometry helpers — no MediaPipe, no OpenCV, just numpy.

Everything here is unit-testable in isolation (and is exercised by
verify_shot_coach.py). Image convention: +x right, +y DOWN.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from . import config as C


# ---------------------------------------------------------------------------
# Basic vector math
# ---------------------------------------------------------------------------
def dist(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.hypot(*(a - b)[:2]))


def joint_angle(a, b, c) -> float:
    """Interior angle (degrees) at vertex b formed by points a-b-c."""
    a, b, c = (np.asarray(p, np.float64)[:2] for p in (a, b, c))
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return float("nan")
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def seg_angle_from_vertical(p_top, p_bottom) -> float:
    """Signed tilt of segment (bottom->top) from the upward vertical, in degrees.

    0 = perfectly vertical (upright). Positive = the top point leans toward +x
    (image right) relative to the bottom; negative = toward -x.
    """
    p_top = np.asarray(p_top, np.float64)[:2]
    p_bottom = np.asarray(p_bottom, np.float64)[:2]
    dx = p_top[0] - p_bottom[0]
    dy = p_bottom[1] - p_top[1]      # upward height (y is down)
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return float("nan")
    return math.degrees(math.atan2(dx, dy))


def seg_angle_from_horizontal(p_a, p_b) -> float:
    """Signed angle (degrees) of segment a->b above the +x horizontal.

    Positive = b is higher than a (smaller y). Range (-180, 180].
    """
    p_a = np.asarray(p_a, np.float64)[:2]
    p_b = np.asarray(p_b, np.float64)[:2]
    dx = p_b[0] - p_a[0]
    dy = p_a[1] - p_b[1]             # up positive
    return math.degrees(math.atan2(dy, dx))


# ---------------------------------------------------------------------------
# Ball-trajectory math
# ---------------------------------------------------------------------------
def launch_angle_deg(vx: float, vy: float) -> float:
    """Launch angle above horizontal given pixel velocity (vy down-positive).

    A ball going up (vy < 0) yields a positive angle. Uses |vx| so the value is
    direction-agnostic (a shot is 'up and toward the rim' either way)."""
    return math.degrees(math.atan2(-vy, abs(vx) + 1e-9))


def descent_angle_deg(vx: float, vy: float) -> float:
    """Angle below horizontal for a descending ball (vy > 0 -> positive)."""
    return math.degrees(math.atan2(vy, abs(vx) + 1e-9))


def fit_line(t: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
    """Least-squares x = m*t + c. Returns (m, c)."""
    t = np.asarray(t, np.float64)
    x = np.asarray(x, np.float64)
    if len(t) < 2:
        return 0.0, float(x[0]) if len(x) else 0.0
    A = np.vstack([t, np.ones_like(t)]).T
    m, c = np.linalg.lstsq(A, x, rcond=None)[0]
    return float(m), float(c)


def fit_parabola(t: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares y = a*t^2 + b*t + c. Returns (a, b, c).

    With y measured downward, gravity gives a > 0 for real arcs."""
    t = np.asarray(t, np.float64)
    y = np.asarray(y, np.float64)
    if len(t) < 3:
        m, c = fit_line(t, y)
        return 0.0, m, c
    A = np.vstack([t * t, t, np.ones_like(t)]).T
    a, b, c = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b), float(c)


def parabola_apex_t(a: float, b: float) -> Optional[float]:
    """Time of the vertical extremum of y = a t^2 + b t + c (apex when a>0)."""
    if abs(a) < 1e-12:
        return None
    return -b / (2.0 * a)


def velocity_from_fit(t0: float, ax: float, bx: float, ay: float, by: float,
                      t_eval: float) -> Tuple[float, float]:
    """Velocity (vx, vy) at t_eval from fitted x(t)=ax*t+bx, y(t)=ay*t^2+by*t+c.

    (ax is the slope of the linear x-fit; ay,by are the quadratic y-fit.)"""
    vx = ax
    vy = 2.0 * ay * t_eval + by
    return float(vx), float(vy)


def finite_diff_velocity(ts: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Per-sample velocity via central differences. xy is (N,2); returns (N,2)."""
    ts = np.asarray(ts, np.float64)
    xy = np.asarray(xy, np.float64)
    if len(ts) < 2:
        return np.zeros_like(xy)
    vx = np.gradient(xy[:, 0], ts)
    vy = np.gradient(xy[:, 1], ts)
    return np.stack([vx, vy], axis=1)


# ---------------------------------------------------------------------------
# Pose-derived scene geometry
# ---------------------------------------------------------------------------
def _visible(pose, idx, vis_thresh=0.3) -> bool:
    return bool(pose.vis[idx] >= vis_thresh)


def floor_y(pose, vis_thresh=0.3) -> float:
    """Estimated floor level = lowest (largest-y) visible foot landmark."""
    ids = [C.LEFT_ANKLE, C.RIGHT_ANKLE, C.LEFT_HEEL, C.RIGHT_HEEL,
           C.LEFT_FOOT_INDEX, C.RIGHT_FOOT_INDEX]
    ys = [pose.lm[i, 1] for i in ids if _visible(pose, i, vis_thresh)]
    if not ys:
        ys = [pose.lm[i, 1] for i in (C.LEFT_ANKLE, C.RIGHT_ANKLE)]
    return float(max(ys))


def head_y(pose, vis_thresh=0.3) -> float:
    """Top-of-head estimate = highest (smallest-y) visible head landmark."""
    ids = [C.NOSE, C.LEFT_EYE, C.RIGHT_EYE, C.LEFT_EAR, C.RIGHT_EAR]
    ys = [pose.lm[i, 1] for i in ids if _visible(pose, i, vis_thresh)]
    if not ys:
        ys = [pose.lm[C.NOSE, 1]]
    return float(min(ys))


def standing_height_px(pose, vis_thresh=0.3) -> float:
    """Floor-to-head height in px (a stand-in for player height)."""
    return float(floor_y(pose, vis_thresh) - head_y(pose, vis_thresh))


def shoulder_width_px(pose) -> float:
    return dist(pose.lm[C.LEFT_SHOULDER], pose.lm[C.RIGHT_SHOULDER]) + 1e-6


def hip_center(pose) -> np.ndarray:
    return 0.5 * (pose.lm[C.LEFT_HIP] + pose.lm[C.RIGHT_HIP])


def shoulder_center(pose) -> np.ndarray:
    return 0.5 * (pose.lm[C.LEFT_SHOULDER] + pose.lm[C.RIGHT_SHOULDER])


def ankle_center(pose) -> np.ndarray:
    return 0.5 * (pose.lm[C.LEFT_ANKLE] + pose.lm[C.RIGHT_ANKLE])
