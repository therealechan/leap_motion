#!/usr/bin/env python3
"""Synthetic shot generator — the offline test oracle.

Produces physically exact projectile ball tracks, a static rim, and stick-figure
poses with *planted* mechanics (lean, stance width, elbow flare, ...), plus the
ground-truth labels. `verify_shot_coach.py` runs the real analysis pipeline on
this and asserts it recovers the planted values. No camera, no real footage.

All geometry is built from the rim's px_per_ft so the synthetic world matches the
units the metric code expects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from . import config as C
from .types import BallObs, PoseObs, RimModel

GRAVITY_FT = 32.2  # ft/s^2


@dataclass
class ShotSpec:
    handedness: str = "R"
    release_x_ft: float = 0.0       # shooter horizontal offset from rim center (+ = right)
    release_height_ft: float = 7.8  # release height above the floor
    apex_above_rim_ft: float = 4.0  # arc peak above the rim (<=0 => airball/short)
    crossing_offset_ft: float = 0.0 # ball crossing vs rim center (+ = right of center)
    lateral_lean_deg: float = 0.0   # planted shoulder-line tilt (+ = toward +x)
    base_width_ratio: float = 1.30  # ankle separation / shoulder width
    elbow_flare_deg: float = 6.0    # planted upper-arm deviation from vertical
    guide_sep_ratio: float = 0.25   # off-hand separation from ball / shoulder width
    gather_s: float = 0.35
    follow_through_s: float = 0.50


@dataclass
class GTShot:
    spec: ShotSpec
    start_frame: int
    release_frame: int
    rim_frame: Optional[int]
    release_angle_deg: float
    release_speed_px_s: float
    make: bool
    miss_type: str


@dataclass
class SynthSession:
    balls: List[BallObs]
    poses: List[PoseObs]
    rim: RimModel
    fps: float
    gts: List[GTShot]
    size: Tuple[int, int]  # (W, H)


# ---------------------------------------------------------------------------
def make_rim(W=1280, H=720, rim_width_px=40) -> RimModel:
    return RimModel(
        cx=W / 2.0, cy=150.0, width=float(rim_width_px),
        backboard=(W / 2.0 - 110, 60.0, 220.0, 120.0),
        px_per_ft=rim_width_px / C.RIM_DIAMETER_FT,
        camera_view="front", source="synthetic",
    )


def _humanoid(hip_cx, floor_y, ppf, lean_deg, base_ratio, hand,
              flare_deg, ball_xy, arm_up: bool, guide_sep_ratio) -> Tuple[np.ndarray, np.ndarray]:
    """Build one (33,2) pose + visibility. Planted lean/base/flare are exactly
    recoverable by the metric code (same conventions)."""
    lm = np.zeros((C.N_POSE_LANDMARKS, 2), np.float32)
    vis = np.zeros(C.N_POSE_LANDMARKS, np.float32)

    shoulder_w = 1.8 * ppf          # ~1.8 ft across -> px
    half_sh = shoulder_w / 2.0
    hip_w = 1.2 * ppf
    torso_h = 2.0 * ppf             # hip_center -> shoulder_center vertical
    shoulder_cy = floor_y - 5.0 * ppf
    hip_cy = shoulder_cy + torso_h
    nose_y = shoulder_cy - 1.4 * ppf
    knee_y = floor_y - 1.5 * ppf

    # Lean: translate the shoulder line horizontally so that the shoulder-center
    # vs hip-center segment makes exactly `lean_deg` with vertical.
    lean = math.radians(lean_deg)
    shoulder_cx = hip_cx + math.tan(lean) * torso_h

    sgn = +1 if hand == "R" else -1  # shooting side placed on +x for "R"
    sh_S = np.array([shoulder_cx + sgn * half_sh, shoulder_cy], np.float32)
    sh_G = np.array([shoulder_cx - sgn * half_sh, shoulder_cy], np.float32)
    hip_S = np.array([hip_cx + sgn * hip_w / 2, hip_cy], np.float32)
    hip_G = np.array([hip_cx - sgn * hip_w / 2, hip_cy], np.float32)

    # Base / stance.
    base = base_ratio * shoulder_w
    ank_S = np.array([hip_cx + sgn * base / 2, floor_y], np.float32)
    ank_G = np.array([hip_cx - sgn * base / 2, floor_y], np.float32)
    knee_S = np.array([(hip_S[0] + ank_S[0]) / 2, knee_y], np.float32)
    knee_G = np.array([(hip_G[0] + ank_G[0]) / 2, knee_y], np.float32)

    nose = np.array([shoulder_cx, nose_y], np.float32)

    # Shooting arm.
    wrist_S = np.asarray(ball_xy, np.float32).copy()
    if arm_up:
        # Release/follow-through: wrist directly above shooting shoulder.
        wrist_S = np.array([sh_S[0], min(ball_xy[1], sh_S[1] - 2.0 * ppf)], np.float32)
        mid = 0.5 * (sh_S + wrist_S)
        d = math.tan(math.radians(flare_deg)) * (sh_S[1] - mid[1])
        elbow_S = np.array([sh_S[0] + d, mid[1]], np.float32)
        index_S = wrist_S + np.array([0.10 * ppf, 0.55 * ppf], np.float32)  # snapped down
    else:
        # Gather: ball at the pocket, elbow tucked below shoulder.
        elbow_S = np.array([sh_S[0] + sgn * 0.15 * ppf, sh_S[1] + 1.0 * ppf], np.float32)
        index_S = wrist_S + np.array([0.0, 0.25 * ppf], np.float32)

    # Guide hand near the ball.
    guide_off = guide_sep_ratio * shoulder_w
    wrist_G = np.asarray(ball_xy, np.float32) + np.array([-sgn * guide_off, 0.0], np.float32)
    elbow_G = 0.5 * (sh_G + wrist_G) + np.array([-sgn * 0.2 * ppf, 0.3 * ppf], np.float32)
    index_G = wrist_G + np.array([0.0, 0.2 * ppf], np.float32)

    def put(idx, p):
        lm[idx] = p
        vis[idx] = 1.0

    put(C.NOSE, nose)
    put(C.LEFT_EYE, nose + [-6, -4]); put(C.RIGHT_EYE, nose + [6, -4])
    if hand == "R":
        put(C.RIGHT_SHOULDER, sh_S); put(C.LEFT_SHOULDER, sh_G)
        put(C.RIGHT_ELBOW, elbow_S); put(C.LEFT_ELBOW, elbow_G)
        put(C.RIGHT_WRIST, wrist_S); put(C.LEFT_WRIST, wrist_G)
        put(C.RIGHT_INDEX, index_S); put(C.LEFT_INDEX, index_G)
        put(C.RIGHT_HIP, hip_S); put(C.LEFT_HIP, hip_G)
        put(C.RIGHT_KNEE, knee_S); put(C.LEFT_KNEE, knee_G)
        put(C.RIGHT_ANKLE, ank_S); put(C.LEFT_ANKLE, ank_G)
    else:
        put(C.LEFT_SHOULDER, sh_S); put(C.RIGHT_SHOULDER, sh_G)
        put(C.LEFT_ELBOW, elbow_S); put(C.RIGHT_ELBOW, elbow_G)
        put(C.LEFT_WRIST, wrist_S); put(C.RIGHT_WRIST, wrist_G)
        put(C.LEFT_INDEX, index_S); put(C.RIGHT_INDEX, index_G)
        put(C.LEFT_HIP, hip_S); put(C.RIGHT_HIP, hip_G)
        put(C.LEFT_KNEE, knee_S); put(C.RIGHT_KNEE, knee_G)
        put(C.LEFT_ANKLE, ank_S); put(C.RIGHT_ANKLE, ank_G)
    # heels / feet
    put(C.LEFT_HEEL, lm[C.LEFT_ANKLE] + [0, 4]); put(C.RIGHT_HEEL, lm[C.RIGHT_ANKLE] + [0, 4])
    put(C.LEFT_FOOT_INDEX, lm[C.LEFT_ANKLE] + [-8, 6])
    put(C.RIGHT_FOOT_INDEX, lm[C.RIGHT_ANKLE] + [8, 6])
    return lm, vis


def make_session(specs: List[ShotSpec], fps: float = 60.0,
                 W: int = 1280, H: int = 720, rim_width_px: int = 40,
                 gap_s: float = 0.6, seed: int = 0,
                 noise_px: float = 0.0) -> SynthSession:
    rng = np.random.default_rng(seed)
    rim = make_rim(W, H, rim_width_px)
    ppf = rim.px_per_ft
    floor_y = rim.cy + C.RIM_HEIGHT_FT * ppf
    g_px = GRAVITY_FT * ppf
    dt = 1.0 / fps
    ball_r = C.BALL_DIAMETER_FT * ppf / 2.0

    balls: List[BallObs] = []
    poses: List[PoseObs] = []
    gts: List[GTShot] = []

    frame = 0
    t0 = 0.0
    for spec in specs:
        hip_cx = rim.cx + spec.release_x_ft * ppf + (+1 if spec.handedness == "R" else -1) * 0.0
        # Shooting shoulder x (release happens directly above it).
        lean = math.radians(spec.lateral_lean_deg)
        torso_h = 2.0 * ppf
        shoulder_cx = hip_cx + math.tan(lean) * torso_h
        sgn = +1 if spec.handedness == "R" else -1
        x0 = shoulder_cx + sgn * (1.8 * ppf) / 2.0
        y0 = floor_y - spec.release_height_ft * ppf
        xc = rim.cx + spec.crossing_offset_ft * ppf
        yc = rim.cy

        apex_y = rim.cy - spec.apex_above_rim_ft * ppf
        apex_y = min(apex_y, y0 - 0.3 * ppf)        # must rise at least a little
        vy0 = -math.sqrt(2.0 * g_px * (y0 - apex_y))

        # Descending crossing of the rim plane, if the arc reaches it.
        reaches = apex_y <= yc
        if reaches:
            # 0.5 g t^2 + vy0 t + (y0 - yc) = 0 ; take the larger (descending) root
            disc = vy0 * vy0 - 2.0 * g_px * (y0 - yc)
            disc = max(disc, 0.0)
            t_c = (-vy0 + math.sqrt(disc)) / g_px
            vx0 = (xc - x0) / t_c
        else:
            t_apex = -vy0 / g_px
            t_c = None
            vx0 = (rim.cx - x0) / (1.6 * t_apex)    # heads toward rim but falls short

        rel_angle = math.degrees(math.atan2(-vy0, abs(vx0) + 1e-9))
        rel_speed = math.hypot(vx0, vy0)

        # ---- gather phase -------------------------------------------------
        G = max(1, round(spec.gather_s * fps))
        start_frame = frame
        for i in range(G):
            t = t0 + i * dt
            frac = i / G            # last gather frame ends just ABOVE y0 (clean release edge)
            bx = x0
            by = y0 + (1.2 * ppf) * (1.0 - frac)     # ball rises into the set point
            nb = rng.normal(0, noise_px, 2) if noise_px else np.zeros(2)
            balls.append(BallObs(frame, t, float(bx + nb[0]), float(by + nb[1]),
                                 ball_r, 0.95, "synthetic"))
            lm, vis = _humanoid(hip_cx, floor_y, ppf, spec.lateral_lean_deg,
                                spec.base_width_ratio, spec.handedness,
                                spec.elbow_flare_deg, (bx, by), arm_up=False,
                                guide_sep_ratio=spec.guide_sep_ratio)
            poses.append(PoseObs(frame, t, lm, vis))
            frame += 1

        release_frame = frame
        # ---- flight phase -------------------------------------------------
        hold = round(spec.follow_through_s * fps)
        rim_frame = None
        f = 0
        while True:
            t = t0 + (G + f) * dt
            tf = f * dt
            bx = x0 + vx0 * tf
            by = y0 + vy0 * tf + 0.5 * g_px * tf * tf
            if reaches and rim_frame is None and t_c is not None and tf >= t_c:
                rim_frame = frame
            if by > floor_y + 0.5 * ppf or bx < -20 or bx > W + 20 or tf > 2.6:
                break
            nb = rng.normal(0, noise_px, 2) if noise_px else np.zeros(2)
            balls.append(BallObs(frame, t, float(bx + nb[0]), float(by + nb[1]),
                                 ball_r, 0.9, "synthetic"))
            # Pose: shooting arm extended up; wrist holds the release point during
            # the follow-through window, then relaxes downward.
            if f < hold:
                hand_xy = (x0, y0)
            else:
                drop = (f - hold) * dt
                hand_xy = (x0, y0 + min(2.0 * ppf, 220.0 * drop))
            lm, vis = _humanoid(hip_cx, floor_y, ppf, spec.lateral_lean_deg,
                                spec.base_width_ratio, spec.handedness,
                                spec.elbow_flare_deg, hand_xy, arm_up=(f < hold + 3),
                                guide_sep_ratio=spec.guide_sep_ratio)
            poses.append(PoseObs(frame, t, lm, vis))
            frame += 1
            f += 1

        # ground-truth outcome
        if reaches:
            off_rim = (xc - rim.cx) / rim.radius
            if abs(off_rim) <= C.MAKE_RADIUS_FRACTION:
                make, miss = True, "make"
            elif off_rim < 0:
                make, miss = False, "left"
            else:
                make, miss = False, "right"
        else:
            make, miss = False, "short"
        gts.append(GTShot(spec, start_frame, release_frame, rim_frame,
                          rel_angle, rel_speed, make, miss))

        # gap between shots
        gap = max(1, round(gap_s * fps))
        for i in range(gap):
            t = t0 + (G + f + i) * dt
            lm, vis = _humanoid(hip_cx, floor_y, ppf, 0.0, 1.0, spec.handedness,
                                0.0, (hip_cx, floor_y - 4.0 * ppf), arm_up=False,
                                guide_sep_ratio=0.3)
            poses.append(PoseObs(frame, t, lm, vis))
            frame += 1
        t0 = t0 + (G + f + gap) * dt

    return SynthSession(balls, poses, rim, fps, gts, (W, H))
