#!/usr/bin/env python3
"""The numeric core: ball tracking, shot segmentation, per-shot metrics, and
make/miss classification.

Input is whatever the detectors produced: a list of `BallObs`, a list of
`PoseObs`, a calibrated `RimModel`, and the clip fps. Output is a list of
`ShotMetrics` plus the `ShotWindow`s used (so the annotator can highlight them).

Everything here is deterministic and unit-tested against `synth.py` —
see verify_shot_coach.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as C
from . import geom
from .types import (BallObs, PoseObs, RimModel, Outcome, ReleaseMetrics,
                    BodyMetrics, ShotMetrics, ShotWindow)


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------
@dataclass
class Run:
    """A contiguous (gap-filled) ball track."""
    frames: np.ndarray   # (N,) int
    ts: np.ndarray       # (N,) float seconds
    xy: np.ndarray       # (N,2) float px


def ball_by_frame(balls: List[BallObs]) -> Dict[int, BallObs]:
    d: Dict[int, BallObs] = {}
    for b in balls:
        d[b.frame] = b
    return d


def pose_by_frame(poses: List[PoseObs]) -> Dict[int, PoseObs]:
    return {p.frame: p for p in poses}


def build_runs(balls: List[BallObs], max_gap: int = C.DEFAULT_MAX_TRACK_GAP) -> List[Run]:
    """Group ball observations into contiguous runs, linearly interpolating
    internal gaps up to `max_gap` frames."""
    if not balls:
        return []
    bs = sorted(balls, key=lambda b: b.frame)
    runs: List[Run] = []
    cur: List[BallObs] = [bs[0]]
    for b in bs[1:]:
        if b.frame - cur[-1].frame <= max_gap:
            cur.append(b)
        else:
            runs.append(_finish_run(cur))
            cur = [b]
    runs.append(_finish_run(cur))
    return [r for r in runs if len(r.frames) >= 3]


def _finish_run(obs: List[BallObs]) -> Run:
    f0, f1 = obs[0].frame, obs[-1].frame
    frames = np.arange(f0, f1 + 1)
    known_f = np.array([o.frame for o in obs], float)
    xs = np.interp(frames, known_f, [o.cx for o in obs])
    ys = np.interp(frames, known_f, [o.cy for o in obs])
    ts = np.interp(frames, known_f, [o.t for o in obs])
    return Run(frames.astype(int), ts, np.stack([xs, ys], axis=1))


def _smooth(a: np.ndarray, k: int = 3) -> np.ndarray:
    """Moving average that preserves the endpoints (edge-padded, not zero-padded).

    A plain np.convolve(mode='same') zero-pads the boundaries, which collapses the
    first/last sample toward 0 and fabricates a huge spurious velocity there -- that
    would create phantom 'launches' at the tail of every ball run."""
    if len(a) < k or k < 2:
        return a
    pad = k // 2
    ap = np.pad(a, pad, mode="edge")
    kernel = np.ones(k) / k
    return np.convolve(ap, kernel, mode="valid")


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def _ppf(rim: RimModel) -> float:
    return rim.px_per_ft or (rim.width / C.RIM_DIAMETER_FT)


def segment_shots(runs: List[Run], poses: Dict[int, PoseObs], rim: RimModel,
                  fps: float) -> List[ShotWindow]:
    """Find shot attempts: each is the onset of a fast upward ball launch, its
    apex, the rim-plane crossing (if any) and the trailing end of flight."""
    ppf = _ppf(rim)
    v_launch = 6.5 * ppf          # ~6.5 ft/s upward separates a launch from a gather rise
    min_rise = 1.0 * ppf          # ball must climb at least this far to count as a shot
    windows: List[ShotWindow] = []
    sid = 0

    for run in runs:
        if len(run.frames) < 4:
            continue
        cy = _smooth(run.xy[:, 1], 3)
        ts = run.ts
        # vertical velocity (px/s), y-down so up is negative
        vy = np.gradient(cy, ts)
        n = len(run.frames)
        i = 1
        prev_end_i = -1          # end of the previous shot within THIS run (if any)
        while i < n - 1:
            launching = vy[i] < -v_launch and vy[i - 1] >= -v_launch
            if not launching:
                i += 1
                continue
            rel_i = i
            # apex: first frame after release where the ball stops rising
            j = rel_i
            while j < n - 1 and vy[j] < 0:
                j += 1
            apex_i = j
            rise = cy[rel_i] - cy[apex_i]
            if rise < min_rise:
                i = max(rel_i + 1, apex_i)
                continue
            # end of this shot: ball returns below the release height, or run ends
            e = apex_i
            while e < n - 1 and cy[e] < cy[rel_i]:
                e += 1
            end_i = e
            # gather start: the run start for the first shot, but for a 2nd+ shot
            # in the same continuously-tracked run (rebound -> re-shoot) it must
            # start AFTER the previous shot ended, or time_to_release would absorb
            # the whole prior shot.
            start_i = prev_end_i + 1 if prev_end_i >= 0 else 0
            # rim crossing: first descending frame at/after apex reaching rim plane
            rim_i = None
            for k in range(apex_i, end_i + 1):
                if cy[k] >= rim.cy and vy[k] > 0:
                    rim_i = k
                    break
            hand = _handedness_at(run, poses, rel_i)
            windows.append(ShotWindow(
                shot_id=sid,
                start_frame=int(run.frames[start_i]),
                release_frame=int(run.frames[rel_i]),
                apex_frame=int(run.frames[apex_i]),
                rim_frame=int(run.frames[rim_i]) if rim_i is not None else int(run.frames[apex_i]),
                end_frame=int(run.frames[end_i]),
                handedness=hand,
            ))
            sid += 1
            prev_end_i = end_i
            i = end_i + 1
    return windows


def _handedness_at(run: Run, poses: Dict[int, PoseObs], idx: int) -> str:
    f = int(run.frames[idx])
    pose = poses.get(f) or _nearest_pose(poses, f)
    if pose is None:
        return "R"
    ball = run.xy[idx]
    dl = geom.dist(ball, pose.lm[C.LEFT_WRIST])
    dr = geom.dist(ball, pose.lm[C.RIGHT_WRIST])
    return "R" if dr <= dl else "L"


def _nearest_pose(poses: Dict[int, PoseObs], f: int, window: int = 8) -> Optional[PoseObs]:
    for d in range(window + 1):
        if f - d in poses:
            return poses[f - d]
        if f + d in poses:
            return poses[f + d]
    return None


# ---------------------------------------------------------------------------
# Per-shot metrics
# ---------------------------------------------------------------------------
def _run_for_window(runs: List[Run], w: ShotWindow) -> Optional[Run]:
    for r in runs:
        if r.frames[0] <= w.release_frame <= r.frames[-1]:
            return r
    return None


def _flight_slice(run: Run, w: ShotWindow) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ts, xs, ys) from release to end of flight."""
    mask = (run.frames >= w.release_frame) & (run.frames <= w.end_frame)
    return run.ts[mask], run.xy[mask, 0], run.xy[mask, 1]


def compute_release(run: Run, w: ShotWindow, rim: RimModel,
                    floor_y: float, standing_h: float) -> ReleaseMetrics:
    ts, xs, ys = _flight_slice(run, w)
    ppf = _ppf(rim)
    # x(t) linear, y(t) parabola over the flight
    ax, bx = geom.fit_line(ts, xs)
    ay, by, cyc = geom.fit_parabola(ts, ys)

    # release index inside the run
    rel_k = int(np.argmin(np.abs(run.frames - w.release_frame)))
    t_rel = float(run.ts[rel_k])
    rel_cx, rel_cy = float(run.xy[rel_k, 0]), float(run.xy[rel_k, 1])

    vx, vy = geom.velocity_from_fit(t_rel, ax, bx, ay, by, t_rel)
    rel_angle = geom.launch_angle_deg(vx, vy)
    rel_speed = float(np.hypot(vx, vy))
    rel_speed_ft = rel_speed / ppf if ppf else None

    t_apex = geom.parabola_apex_t(ay, by)
    if t_apex is not None:
        apex_cy = float(ay * t_apex * t_apex + by * t_apex + cyc)
    else:
        apex_cy = float(np.min(ys)) if len(ys) else rel_cy
    apex_height = floor_y - apex_cy

    # entry angle at the rim plane (descending)
    entry = None
    t_rim = _descending_cross_time(ay, by, cyc, rim.cy)
    if t_rim is not None:
        vxr, vyr = geom.velocity_from_fit(t_rim, ax, bx, ay, by, t_rim)
        if vyr > 0:
            entry = geom.descent_angle_deg(vxr, vyr)

    rel_height = floor_y - rel_cy
    ratio = rel_height / standing_h if standing_h and standing_h > 1e-3 else float("nan")
    time_to_release = max(0.0, (w.release_frame - w.start_frame) / 1.0) / max(1e-6, _fps_of(run))

    return ReleaseMetrics(
        t_release=t_rel,
        time_to_release=time_to_release,
        release_cx=rel_cx, release_cy=rel_cy,
        release_height_px=rel_height,
        standing_height_px=standing_h,
        release_height_ratio=ratio,
        release_angle_deg=rel_angle,
        release_speed_px_s=rel_speed,
        release_speed_ft_s=rel_speed_ft,
        apex_cy=apex_cy, apex_height_px=apex_height,
        entry_angle_deg=entry,
    )


def _fps_of(run: Run) -> float:
    if len(run.ts) < 2:
        return 30.0
    dt = np.median(np.diff(run.ts))
    return float(1.0 / dt) if dt > 1e-9 else 30.0


def _descending_cross_time(a: float, b: float, c: float, y_plane: float) -> Optional[float]:
    """Larger root of a t^2 + b t + (c - y_plane) = 0 (the descending crossing)."""
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return None
        return (y_plane - c) / b
    disc = b * b - 4 * a * (c - y_plane)
    if disc < 0:
        return None
    sq = np.sqrt(disc)
    # a>0 (y opens downward in image = arc): larger t is the descending branch
    return float((-b + sq) / (2 * a))


def compute_outcome(run: Run, w: ShotWindow, rim: RimModel) -> Outcome:
    """Make/miss + direction from the descending crossing of the rim plane.

    Uses interpolated observations when the ball actually crosses the plane,
    falling back to the parabola fit. Short/airball when the arc never reaches
    rim height."""
    frames = run.frames
    cy = run.xy[:, 1]
    cx = run.xy[:, 0]
    apex_k = int(np.argmin(np.abs(frames - w.apex_frame)))
    end_k = int(np.argmin(np.abs(frames - w.end_frame)))
    apex_cy = float(np.min(cy[max(0, apex_k - 1):apex_k + 2])) if len(cy) else rim.cy

    # never reached the rim plane -> short
    if apex_cy > rim.cy:
        return Outcome(make=False, miss_type="short", cross_x=float("nan"),
                       cross_offset_px=float("nan"), cross_offset_rim=float("nan"),
                       confidence=0.6)

    cross_x = None
    for k in range(apex_k, min(end_k, len(frames) - 1)):
        y0, y1 = cy[k], cy[k + 1]
        if y0 <= rim.cy <= y1 and y1 > y0:           # descending crossing
            frac = (rim.cy - y0) / (y1 - y0 + 1e-9)
            cross_x = float(cx[k] + frac * (cx[k + 1] - cx[k]))
            break
    if cross_x is None:                               # fall back to the fit
        ts, xs, ys = _flight_slice(run, w)
        ax, bx = geom.fit_line(ts, xs)
        ay, by, cyc = geom.fit_parabola(ts, ys)
        t_rim = _descending_cross_time(ay, by, cyc, rim.cy)
        if t_rim is None:
            return Outcome(False, "unknown", float("nan"), float("nan"),
                           float("nan"), 0.3)
        cross_x = float(ax * t_rim + bx)

    offset = cross_x - rim.cx
    offset_rim = offset / rim.radius
    if abs(offset_rim) <= C.MAKE_RADIUS_FRACTION:
        return Outcome(True, "make", cross_x, offset, offset_rim, 0.8)

    view = (rim.camera_view or C.DEFAULT_CAMERA_VIEW).lower()
    if view == "side":
        # travel direction toward the rim determines short vs long
        travel = np.sign(cx[min(apex_k + 1, len(cx) - 1)] - cx[0]) or 1.0
        along = offset * travel
        miss = "short" if along < 0 else "long"
    else:  # front / baseline view -> lateral miss
        miss = "left" if offset < 0 else "right"
    return Outcome(False, miss, cross_x, offset, offset_rim, 0.7)


# ---- body mechanics --------------------------------------------------------
def compute_body(run: Run, w: ShotWindow, poses: Dict[int, PoseObs],
                 fps: float) -> BodyMetrics:
    hand = w.handedness
    rel_pose = poses.get(w.release_frame) or _nearest_pose(poses, w.release_frame)
    if rel_pose is None:
        return BodyMetrics(*([float("nan")] * 8))

    sh_c = geom.shoulder_center(rel_pose)
    hip_c = geom.hip_center(rel_pose)
    ank_c = geom.ankle_center(rel_pose)
    sh_w = geom.shoulder_width_px(rel_pose)
    stand = geom.standing_height_px(rel_pose)

    lateral_lean = geom.seg_angle_from_vertical(sh_c, hip_c)
    # camera-plane sway of the upper body relative to the feet (forward-lean proxy)
    forward_lean = np.degrees(np.arctan2(sh_c[0] - ank_c[0], max(stand, 1e-3)))

    ankle_sep = geom.dist(rel_pose.lm[C.LEFT_ANKLE], rel_pose.lm[C.RIGHT_ANKLE])
    base_ratio = ankle_sep / sh_w

    sh = rel_pose.lm[C.SHOULDER[hand]]
    el = rel_pose.lm[C.ELBOW[hand]]
    wr = rel_pose.lm[C.WRIST[hand]]
    ix = rel_pose.lm[C.INDEX[hand]]
    v = el - sh
    elbow_flare = float(np.degrees(np.arctan2(v[0], -v[1] + 1e-9)))
    # sign so + = elbow flared away from the body midline
    side_sign = +1.0 if (sh[0] - sh_c[0]) >= 0 else -1.0
    elbow_flare *= side_sign

    # off-hand separation from the ball at release, normalized
    rel_k = int(np.argmin(np.abs(run.frames - w.release_frame)))
    ball = run.xy[rel_k]
    guide_wrist = rel_pose.lm[C.WRIST["L" if hand == "R" else "R"]]
    guide_sep = geom.dist(guide_wrist, ball) / sh_w

    # wrist snap: forearm (elbow->wrist) vs hand (wrist->index)
    wrist_snap = geom.joint_angle(el, wr, ix)

    hold = _followthrough_hold(run, w, poses, fps)

    # Stance (a)symmetry: how evenly the two feet straddle the body's midline.
    # 0 = balanced; larger = one foot set wider/narrower than the other.
    hipx = hip_c[0]
    l_off = abs(rel_pose.lm[C.LEFT_ANKLE][0] - hipx)
    r_off = abs(rel_pose.lm[C.RIGHT_ANKLE][0] - hipx)
    return BodyMetrics(
        foot_symmetry=float(abs(l_off - r_off) / sh_w),
        base_width_ratio=float(base_ratio),
        lateral_lean_deg=float(lateral_lean),
        forward_lean_deg=float(forward_lean),
        elbow_flare_deg=float(elbow_flare),
        guide_hand_sep=float(guide_sep),
        followthrough_hold_s=float(hold),
        wrist_snap_deg=float(wrist_snap),
    )


def _followthrough_hold(run: Run, w: ShotWindow, poses: Dict[int, PoseObs],
                        fps: float) -> float:
    """Seconds the shooting wrist stayed near its release position."""
    hand = w.handedness
    rel_pose = poses.get(w.release_frame) or _nearest_pose(poses, w.release_frame)
    if rel_pose is None:
        return 0.0
    sh_w = geom.shoulder_width_px(rel_pose)
    ref = rel_pose.lm[C.WRIST[hand]].copy()
    thresh = 0.5 * sh_w
    held = 0
    f = w.release_frame
    while f <= w.end_frame + int(fps):           # allow a little past flight
        p = poses.get(f)
        if p is None:
            break
        if geom.dist(p.lm[C.WRIST[hand]], ref) <= thresh:
            held += 1
            f += 1
        else:
            break
    return held / max(1e-6, fps)


# ---- floor / standing height for the shot ---------------------------------
def _floor_and_height(poses: Dict[int, PoseObs], w: ShotWindow) -> Tuple[float, float]:
    """Floor level (median over the shot) and standing height (from a gather
    frame where the player is upright)."""
    floors, heights = [], []
    for f in range(w.start_frame, w.release_frame + 1):
        p = poses.get(f)
        if p is None:
            continue
        floors.append(geom.floor_y(p))
        heights.append(geom.standing_height_px(p))
    if not floors:
        p = _nearest_pose(poses, w.release_frame)
        if p is not None:
            floors.append(geom.floor_y(p))
            heights.append(geom.standing_height_px(p))
    floor = float(np.median(floors)) if floors else 0.0
    # standing height: use the gather (earliest) frame, player upright
    height = float(np.median(heights)) if heights else float("nan")
    return floor, height


# ---- zone / distance -------------------------------------------------------
def classify_zone(rim: RimModel, release_cx: float, release_cy: float
                  ) -> Tuple[str, Optional[float]]:
    """Approximate court zone + distance (ft) from rim, single-camera estimate.

    Without a full court homography this uses the horizontal offset of the
    release from the rim as a proxy for distance — documented as approximate."""
    ppf = rim.px_per_ft
    if not ppf:
        return "unknown", None
    dist_ft = abs(release_cx - rim.cx) / ppf
    if abs(dist_ft - C.FREE_THROW_DIST_FT) <= C.FREE_THROW_TOLERANCE_FT:
        return "free_throw", dist_ft
    zone = "unknown"
    for max_d, name in C.ZONE_BY_DISTANCE:
        if dist_ft <= max_d:
            zone = name
            break
    return zone, dist_ft


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------
def analyze(balls: List[BallObs], poses: List[PoseObs], rim: RimModel,
            fps: float, camera_view: Optional[str] = None,
            max_gap: int = C.DEFAULT_MAX_TRACK_GAP
            ) -> Tuple[List[ShotMetrics], List[ShotWindow]]:
    if camera_view:
        rim.camera_view = camera_view
    pbf = pose_by_frame(poses)
    runs = build_runs(balls, max_gap)
    windows = segment_shots(runs, pbf, rim, fps)

    shots: List[ShotMetrics] = []
    for w in windows:
        run = _run_for_window(runs, w)
        if run is None:
            continue
        floor_y, standing_h = _floor_and_height(pbf, w)
        release = compute_release(run, w, rim, floor_y, standing_h)
        outcome = compute_outcome(run, w, rim)
        body = compute_body(run, w, pbf, fps)
        zone, dist_ft = classify_zone(rim, release.release_cx, release.release_cy)
        conf = float(np.clip(0.4 + 0.3 * outcome.confidence
                             + (0.2 if not np.isnan(body.lateral_lean_deg) else 0.0), 0, 1))
        shots.append(ShotMetrics(
            shot_id=w.shot_id, handedness=w.handedness, zone=zone,
            distance_ft=dist_ft, outcome=outcome, release=release, body=body,
            confidence=conf,
        ))
    return shots, windows
