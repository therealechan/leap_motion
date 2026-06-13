#!/usr/bin/env python3
"""
Flame Blade — hold a sword (or any long straight object), the WHOLE blade
catches fire, and the flame sways/trails as you swing it.

Built on the MacBook camera. MediaPipe HandLandmarker finds the hand that grips
the hilt; a `SwordDetector` then locks onto the actual blade in the image
(a long straight object emanating from the grip) using Canny + Hough lines with
a "the grip lies on the blade line" test that rejects background edges and the
forearm. Fire is injected along the whole hilt->tip line into the same
heat-field `FireSystem` from hand_fire.py; because that field persists and
rises, a swung blade leaves a trailing, swaying flame for free, with an added
motion-streak + spark whoosh for fast slashes.

Hold a stick/ruler/broom in a fist and raise it — after a moment the blade
ignites. Swing it and the fire trails. Open your hand or lower the blade out of
frame to put it out. Two hands on one hilt → a fatter two-handed greatsword.

Controls (window focused)
    q / ESC  quit        h  HUD        s  hand skeleton      e  detector debug
    c        clear/extinguish all      space  freeze         m  mirror

Run
    python3 sword_fire.py
    python3 sword_fire.py --camera 1
    python3 sword_fire.py --no-mirror
"""

import argparse
import collections
import math
import sys
import time

import cv2
import numpy as np
import mediapipe as mp

import hand_fire as hf
from hand_fire import (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP,
                       palm_center, hand_scale, classify_pose)


# ===========================================================================
# SwordDetector — Hough-line blade detector anchored at the hand grip.
# (From the design workflow: 0.0 deg mean angle error on synthetic ground
# truth, no false locks on distractor/no-sword scenes, locked onto a real
# fencer's epee; ~3 ms/frame @720p. Has its own confidence + grace.)
# ===========================================================================
def _unit(v):
    n = math.hypot(v[0], v[1])
    return (0.0, 0.0) if n < 1e-9 else (v[0] / n, v[1] / n)


def _ang_diff(a, b):
    d = abs(a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


class SwordDetector:
    """Detect a long straight object emanating from a grip. Pixels, x right /
    y down; angle = atan2(dy, dx) (blade pointing up = -pi/2)."""

    def __init__(self,
                 roi_len_scale=14.0, roi_wid_scale=7.0, min_len_scale=2.2,
                 canny_lo=40, canny_hi=120, hough_thresh=22,
                 hough_min_frac=0.12, hough_max_gap_scale=1.2,
                 near_grip_scale=3.0, grip_on_line_scale=1.1,
                 prior_cone_deg=55.0, parallel_band_scale=0.7,
                 confirm_frames=3, conf_up=0.34, conf_down=0.16,
                 conf_present=0.55, conf_drop=0.22, grace_sec=0.45,
                 ema_angle=0.45, ema_tip=0.45, ema_len=0.4,
                 max_angle_rate_deg=1300.0):
        self.roi_len_scale = roi_len_scale; self.roi_wid_scale = roi_wid_scale
        self.min_len_scale = min_len_scale
        self.canny_lo = canny_lo; self.canny_hi = canny_hi
        self.hough_thresh = hough_thresh; self.hough_min_frac = hough_min_frac
        self.hough_max_gap_scale = hough_max_gap_scale
        self.near_grip_scale = near_grip_scale
        self.grip_on_line_scale = grip_on_line_scale
        self.prior_cone = math.radians(prior_cone_deg)
        self.parallel_band_scale = parallel_band_scale
        self.confirm_frames = confirm_frames
        self.conf_up = conf_up; self.conf_down = conf_down
        self.conf_present = conf_present; self.conf_drop = conf_drop
        self.grace_sec = grace_sec
        self.ema_angle = ema_angle; self.ema_tip = ema_tip; self.ema_len = ema_len
        self.max_angle_rate = math.radians(max_angle_rate_deg)  # deg/sec -> rad/sec
        self.confidence = 0.0; self.hit_streak = 0; self.present = False
        self.s_angle = None; self.s_len = None; self.s_tip = None; self.s_hilt = None
        self.last_good_t = -1e9; self.last_t = None

    def reset(self):
        self.confidence = 0.0; self.hit_streak = 0; self.present = False
        self.s_angle = self.s_len = self.s_tip = self.s_hilt = None

    def _candidate(self, frame_bgr, grip, prior, scale):
        H, W = frame_bgr.shape[:2]
        gx, gy = float(grip[0]), float(grip[1])
        pdir = _unit(prior) if prior is not None else None
        if pdir == (0.0, 0.0):
            pdir = None
        pang = math.atan2(pdir[1], pdir[0]) if pdir is not None else None
        roi_len = min(self.roi_len_scale * scale, 0.62 * max(H, W))  # cap ROI size
        roi_wid = self.roi_wid_scale * scale
        if pdir is not None:
            cx = gx + pdir[0] * roi_len * 0.5; cy = gy + pdir[1] * roi_len * 0.5
            half = roi_len * 0.5 + roi_wid
        else:
            cx, cy = gx, gy; half = roi_len + roi_wid
        x0 = int(max(0, cx - half)); x1 = int(min(W, cx + half))
        y0 = int(max(0, cy - half)); y1 = int(min(H, cy + half))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        roi = frame_bgr[y0:y1, x0:x1]
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        edges = cv2.Canny(gray, self.canny_lo, self.canny_hi)
        min_line = max(12, int(self.hough_min_frac * roi_len))
        max_gap = max(6, int(self.hough_max_gap_scale * scale))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=self.hough_thresh,
                                minLineLength=min_line, maxLineGap=max_gap)
        if lines is None:
            return None
        near_grip = self.near_grip_scale * scale
        min_len = self.min_len_scale * scale
        cone = self.prior_cone
        max_off = self.grip_on_line_scale * scale
        best = None; best_score = -1.0
        for ln in lines[:, 0, :]:
            ax, ay = float(ln[0]) + x0, float(ln[1]) + y0
            bx, by = float(ln[2]) + x0, float(ln[3]) + y0
            da = math.hypot(ax - gx, ay - gy); db = math.hypot(bx - gx, by - gy)
            if db < da:
                ax, ay, bx, by, da, db = bx, by, ax, ay, db, da
            if math.hypot(bx - ax, by - ay) < min_len:
                continue
            if da > near_grip:
                continue
            sd = _unit((bx - ax, by - ay))
            if sd == (0.0, 0.0):
                continue
            grip_off = abs((gx - ax) * (-sd[1]) + (gy - ay) * sd[0])
            if grip_off > max_off:        # grip must lie ON the line (key blade test)
                continue
            if (bx - gx) * sd[0] + (by - gy) * sd[1] < 0:
                sd = (-sd[0], -sd[1])
            ang = math.atan2(sd[1], sd[0])
            if pang is not None and _ang_diff(ang, pang) > cone:
                continue
            ray = _unit((bx - gx, by - gy))
            straight = abs(ray[0] * sd[0] + ray[1] * sd[1])
            length = (bx - gx) * sd[0] + (by - gy) * sd[1]
            if length < min_len:
                continue
            par = self._parallel_support(edges, x0, y0, gx, gy, ang, length, scale)
            len_score = min(1.0, length / roi_len)
            prior_score = 1.0 if pang is None else 1.0 - (_ang_diff(ang, pang) / cone)
            on_line = 1.0 - min(1.0, grip_off / max_off)
            score = (1.5 * len_score + 1.1 * straight + 1.8 * par
                     + 0.7 * prior_score + 0.6 * on_line)
            if score > best_score:
                best_score = score
                best = dict(angle=ang, length=length,
                            tip=(gx + sd[0] * length, gy + sd[1] * length),
                            straight=straight, par=par, on_line=on_line,
                            raw_score=score)
        return best

    def _parallel_support(self, edges, x0, y0, gx, gy, ang, length, scale):
        """Fraction of axis samples with a Canny edge on BOTH perpendicular
        sides within a tight band (steel has two parallel edges; a lone
        background line has at most one)."""
        h, w = edges.shape
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, ca
        band = max(3.0, self.parallel_band_scale * scale)
        n = 16; both = 0
        for i in range(1, n + 1):
            r = length * (i / (n + 1.0))
            mx = gx + ca * r; my = gy + sa * r
            sides = 0
            for side in (1, -1):
                k = 1.0; got = False
                while k <= band:
                    sx = int(round(mx + px * side * k - x0))
                    sy = int(round(my + py * side * k - y0))
                    if 0 <= sx < w and 0 <= sy < h and edges[sy, sx] > 0:
                        got = True; break
                    k += 1.0
                if got:
                    sides += 1
            if sides == 2:
                both += 1
        return both / float(n)

    def update(self, frame_bgr, grip_xy, prior_dir, hand_scale_px, t):
        if hand_scale_px is None or hand_scale_px <= 0:
            hand_scale_px = 60.0
        dt = 0.0 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        cand = None
        if grip_xy is not None and frame_bgr is not None:
            cand = self._candidate(frame_bgr, grip_xy, prior_dir, hand_scale_px)
        accepted = False
        if cand is not None and cand["straight"] >= 0.92 and cand["par"] >= 0.45 \
                and cand["on_line"] >= 0.30 and cand["raw_score"] >= 2.4:
            allowed = self.max_angle_rate * max(dt, 1e-3)   # bigger jumps OK at low fps
            if not (self.s_angle is not None and self.present
                    and _ang_diff(cand["angle"], self.s_angle) > allowed):
                accepted = True
        if accepted:
            self.hit_streak += 1
            self.confidence = min(1.0, self.confidence + self.conf_up)
            self.last_good_t = t
            a = cand["angle"]
            if self.s_angle is None:
                self.s_angle = a; self.s_len = cand["length"]; self.s_tip = list(cand["tip"])
            else:
                rate = _ang_diff(a, self.s_angle) / dt if dt > 1e-3 else 0.0
                boost = min(1.0, rate / 6.0)              # less lag during fast swings
                ea = self.ema_angle + (0.95 - self.ema_angle) * boost
                el = self.ema_len + (0.9 - self.ema_len) * boost
                cx = (1 - ea) * math.cos(self.s_angle) + ea * math.cos(a)
                cy = (1 - ea) * math.sin(self.s_angle) + ea * math.sin(a)
                self.s_angle = math.atan2(cy, cx)
                self.s_len = (1 - el) * self.s_len + el * cand["length"]
        else:
            self.hit_streak = 0
            self.confidence = max(0.0, self.confidence - self.conf_down)
        if grip_xy is not None:           # follow the LIVE grip even during grace
            self.s_hilt = (float(grip_xy[0]), float(grip_xy[1]))
        if not self.present:
            if self.confidence >= self.conf_present and (
                    self.hit_streak >= self.confirm_frames
                    or (accepted and self.confidence >= 0.9)):
                self.present = True
        else:
            if self.confidence < self.conf_drop and (t - self.last_good_t) > self.grace_sec:
                self.present = False
                self.s_angle = self.s_len = self.s_tip = None
        if self.present and self.s_angle is not None:
            hx, hy = self.s_hilt           # re-anchor tip on the current grip
            tip = (hx + math.cos(self.s_angle) * self.s_len,
                   hy + math.sin(self.s_angle) * self.s_len)
            return dict(present=True, hilt=(hx, hy), tip=tip,
                        angle=self.s_angle, length=self.s_len,
                        confidence=self.confidence)
        return dict(present=False, hilt=None, tip=None, angle=None,
                    length=None, confidence=self.confidence)


# ===========================================================================
# Blade rendering — inject fire along the whole hilt->tip line.
# (From the design workflow's tested renderer: tapered body + white-hot core +
# fast-swing motion streak. ~48-70 FPS @720p.)
# ===========================================================================
def emit_blade(fire, hilt, tip, lit=1.0, swing_speed=0.0,
               base_radius=46.0, tip_radius=20.0, spacing=14.0,
               core_boost=True, prev_tip=None, prev_hilt=None,
               motion_streak=True):
    """Make the whole blade burn by injecting heat along hilt->tip into a
    hand_fire.FireSystem. Call once per frame BEFORE fire.update(dt)."""
    hx, hy = float(hilt[0]), float(hilt[1])
    tx, ty = float(tip[0]), float(tip[1])
    sw = min(1.0, swing_speed / 1500.0)
    base_strength = (0.58 + 0.42 * lit) * (1.0 + 0.30 * sw)

    def _emit_line(ax, ay, bx, by, strength_scale=1.0, radius_scale=1.0):
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 1.0:
            return
        n = max(2, int(length / spacing) + 1)
        for i in range(n):
            t = i / (n - 1)
            x = ax + dx * t
            y = ay + dy * t
            r = (base_radius * (1.0 - t) + tip_radius * t) * radius_scale
            s = base_strength * (1.0 - 0.18 * t) * strength_scale
            fire.emit(x, y, radius_px=max(4.0, r), strength=min(1.0, s))

    # 1) main blade body, tapering toward the tip
    _emit_line(hx, hy, tx, ty)

    # 2) thin white-hot core down the centerline
    if core_boost:
        dx, dy = tx - hx, ty - hy
        length = math.hypot(dx, dy)
        if length >= 1.0:
            nc = max(2, int(length / (spacing * 0.7)) + 1)
            for i in range(nc):
                t = i / (nc - 1)
                x = hx + dx * t
                y = hy + dy * t
                r = max(6.0, (base_radius * (1.0 - t) + tip_radius * t) * 0.34)
                s = (0.92 + 0.08 * lit) * (1.0 - 0.12 * t)
                fire.emit(x, y, radius_px=r, strength=min(1.0, s))

    # 3) fast-swing whoosh: fill the swept quad between prev and current blade
    if (motion_streak and prev_tip is not None and prev_hilt is not None
            and sw > 0.15):
        phx, phy = float(prev_hilt[0]), float(prev_hilt[1])
        ptx, pty = float(prev_tip[0]), float(prev_tip[1])
        steps = 2 + int(4 * sw)
        for j in range(1, steps):
            f = j / steps
            ax = phx + (hx - phx) * f
            ay = phy + (hy - phy) * f
            bx = ptx + (tx - ptx) * f
            by = pty + (ty - pty) * f
            _emit_line(ax, ay, bx, by,
                       strength_scale=0.45 + 0.35 * f, radius_scale=0.85)


# ===========================================================================
# Flame color palettes + blade-glint ("刀光") trail
# ===========================================================================
def _lut_from_stops(stops):
    """Build a 256-entry uint8 BGR LUT from (pos, BGR) gradient stops."""
    lut = np.zeros((256, 3), np.float32)
    for i in range(256):
        t = i / 255.0
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0 + 1e-9)
                lut[i] = [c0[j] + (c1[j] - c0[j]) * f for j in range(3)]
                break
    return lut.astype(np.uint8)


# Each palette: a heat LUT (cool->hot, BGR), a spark tint, and a glint (刀光) color.
PALETTES = [
    {"name": "Ember", "spark": (40, 160, 255), "glint": (190, 235, 255),
     "lut": _lut_from_stops([(0.00, (0, 0, 0)), (0.10, (6, 0, 24)),
        (0.26, (12, 8, 110)), (0.46, (22, 50, 210)), (0.66, (55, 145, 255)),
        (0.84, (140, 225, 255)), (1.00, (240, 255, 255))])},
    {"name": "Azure", "spark": (255, 150, 40), "glint": (255, 235, 200),
     "lut": _lut_from_stops([(0.00, (0, 0, 0)), (0.12, (40, 8, 6)),
        (0.30, (150, 40, 10)), (0.50, (255, 90, 20)), (0.70, (255, 170, 80)),
        (0.86, (255, 225, 180)), (1.00, (255, 250, 240))])},
    {"name": "Verdant", "spark": (60, 220, 90), "glint": (200, 255, 210),
     "lut": _lut_from_stops([(0.00, (0, 0, 0)), (0.12, (6, 30, 6)),
        (0.30, (12, 110, 20)), (0.50, (40, 210, 60)), (0.70, (120, 255, 150)),
        (0.86, (210, 255, 220)), (1.00, (245, 255, 250))])},
    {"name": "Mystic", "spark": (230, 60, 230), "glint": (250, 210, 255),
     "lut": _lut_from_stops([(0.00, (0, 0, 0)), (0.12, (30, 4, 30)),
        (0.30, (120, 12, 120)), (0.50, (210, 40, 210)), (0.70, (240, 120, 255)),
        (0.86, (250, 200, 255)), (1.00, (255, 245, 255))])},
    {"name": "Spectral", "spark": (230, 230, 235), "glint": (255, 255, 255),
     "lut": _lut_from_stops([(0.00, (0, 0, 0)), (0.15, (40, 30, 25)),
        (0.40, (160, 130, 110)), (0.70, (240, 225, 210)), (1.00, (255, 255, 255))])},
]


class TintedSparks(hf.SparkSystem):
    """Spark burst whose embers are tinted to match the current flame color."""

    def __init__(self, tint=(40, 160, 255), max_sparks=400):
        super().__init__(max_sparks)
        self.tint = tint

    def render(self, frame):
        b, g, r = self.tint
        for x, y, _, _, life, maxlife in self.p:
            t = max(0.0, min(1.0, life / maxlife))
            col = (min(255, int(b * t + 30 * t)),   # young sparks brighten toward white
                   min(255, int(g * t + 45 * t)),
                   min(255, int(r * t + 50 * t)))
            cv2.circle(frame, (int(x), int(y)), 2, col, -1, cv2.LINE_AA)


def render_trails(out, blades, glint, enabled):
    """Draw the bright fading slash-arc (刀光) swept by each lit blade."""
    if not enabled:
        return out
    h, w = out.shape[:2]
    glow = None
    for bl in blades.values():
        tr = bl.trail
        m = len(tr)
        if not bl.lit or m < 2:
            continue
        for i in range(m - 1):
            h0, t0, _ = tr[i]
            h1, t1, s1 = tr[i + 1]
            strength = s1 * ((i + 1) / m)          # newer + stronger-swing = brighter
            if strength < 0.06:
                continue
            if glow is None:
                glow = np.zeros((h, w, 3), np.uint8)
            quad = np.array([h0, t0, t1, h1], np.int32)
            cv2.fillConvexPoly(glow, quad, tuple(int(c * strength) for c in glint))
        if (glow is not None and bl.held_now and bl.tip is not None
                and bl.hilt is not None and tr[-1][2] > 0.12):
            cv2.line(glow, tuple(bl.hilt.astype(int)), tuple(bl.tip.astype(int)),
                     glint, 2, cv2.LINE_AA)            # crisp leading edge (only while held)
    if glow is None:
        return out
    out = cv2.add(out, glow)                            # crisp arc
    halo = cv2.resize(glow, (w // 3, h // 3), interpolation=cv2.INTER_LINEAR)
    halo = cv2.GaussianBlur(halo, (0, 0), sigmaX=3)
    halo = cv2.resize((halo * 0.7).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(out, halo)                           # soft glow halo


# ===========================================================================
# Per-hand geometry + per-blade state
# ===========================================================================
def grip_and_prior(lm_px):
    """Hilt point + the prior blade direction (out of the top of the fist)."""
    mcp = lm_px[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(0)
    grip = 0.30 * palm_center(lm_px) + 0.70 * mcp
    prior = mcp - lm_px[WRIST]
    prior = prior / (np.linalg.norm(prior) + 1e-6)
    return grip.astype(np.float32), prior.astype(np.float32)


def grip_ok(lm_px):
    """True when the hand is gripping a hilt (a fist or near-fist)."""
    pose, fm = classify_pose(lm_px)
    return pose == "FIST" or (pose == "PARTIAL" and fm < 1.25)


def two_handed(gL, gR, sL, sR, dL, dR):
    """Both fists on one hilt: grips close AND blade priors near-parallel."""
    avg = 0.5 * (sL + sR)
    close = np.linalg.norm(gL - gR) < 1.7 * avg
    aligned = float(np.dot(dL, dR)) > 0.80
    return close and aligned


def apply_merge_transition(merged, prev_merged, blades, detectors):
    """On a merge/un-merge flip, hard-clear the blades that just lost their
    region (so flames don't overlap or carry stale velocity) and reset the
    detectors of the side about to re-form (so it starts clean)."""
    if merged == prev_merged:
        return
    kill_keys = ("Left", "Right") if merged else ("BOTH",)
    reset_keys = ("BOTH",) if merged else ("Left", "Right")
    for k in kill_keys:
        b = blades.get(k)
        if b is not None:
            b.lit = False; b.intensity = 0.0; b.target = 0.0
            b.tip = None; b.prev_tip = b.prev_hilt = None; b.held_now = False
            b.trail.clear()
        if k in detectors:
            detectors[k].reset()
    for k in reset_keys:
        if k in detectors:
            detectors[k].reset()


class Blade:
    """Lit state for one blade (single- or two-handed), keyed by hand label."""

    GRIP_GRACE = 0.30   # tolerate a brief hand-open / pose flicker mid-swing

    def __init__(self, key):
        self.key = key
        self.lit = False
        self.intensity = 0.0
        self.target = 0.0
        self.hilt = None
        self.tip = None
        self.length = 0.0
        self.prev_tip = None
        self.prev_hilt = None
        self.swing_speed = 0.0
        self.last_grip_ok = -1e9
        self.flash = 0.0
        self.held_now = False
        self.last_ignite_t = -1e9
        self.trail = collections.deque(maxlen=12)   # recent (hilt, tip, glint) for 刀光

    def update(self, present, gok, hilt, tip, length, conf, dt, now):
        """Advance lit/intensity/velocity. Returns True on the ignite edge."""
        if gok:
            self.last_grip_ok = now
        held = present and (now - self.last_grip_ok) <= self.GRIP_GRACE
        was_lit = self.lit
        if held:
            self.hilt = np.asarray(hilt, np.float32)
            new_tip = np.asarray(tip, np.float32)
            if self.prev_tip is not None and dt > 1e-3:
                inst = min(4000.0, float(np.linalg.norm(new_tip - self.prev_tip) / dt))
                self.swing_speed = 0.6 * self.swing_speed + 0.4 * inst
            self.tip = new_tip
            self.length = float(length)
            self.lit = True
            # dim while the detector is only coasting on its grace window
            self.target = float(np.clip(0.35 + 0.65 * conf, 0.35, 1.0))
        else:
            self.target = 0.0
            self.swing_speed *= 0.5 ** (dt / 0.06)     # frame-rate-independent decay
            self.prev_tip = self.prev_hilt = None        # no stale velocity baseline
        rate = 2.5 if self.target < self.intensity else 1.4
        step = rate * dt
        self.intensity = float(np.clip(
            self.intensity + max(-step, min(step, self.target - self.intensity)), 0.0, 1.0))
        if self.lit and self.target == 0.0 and self.intensity < 0.03:
            self.lit = False
            self.prev_tip = self.prev_hilt = None
            self.trail.clear()
        self.flash = max(0.0, self.flash - dt)
        self.held_now = held
        ignited = self.lit and not was_lit and (now - self.last_ignite_t) > 0.5
        if ignited:
            self.flash = 0.7
            self.last_ignite_t = now
        return ignited

    def emit(self, fire, sparks, base_radius, tip_radius):
        if not (self.lit and self.intensity > 0.02 and self.tip is not None):
            return
        # Only use last-frame endpoints (for the swing streak/sparks) when the
        # blade was actually held this frame — never across a re-acquire gap.
        pt = self.prev_tip if self.held_now else None
        ph = self.prev_hilt if self.held_now else None
        emit_blade(fire, self.hilt, self.tip, lit=self.intensity,
                   swing_speed=self.swing_speed, base_radius=base_radius,
                   tip_radius=tip_radius, prev_tip=pt, prev_hilt=ph)
        if self.held_now and self.swing_speed > 900.0:
            sparks.burst(int(self.tip[0]), int(self.tip[1]),
                         n=int(min(50, self.swing_speed / 60.0)),
                         speed=self.swing_speed * 0.6, up_bias=0.3)
        if self.held_now:
            glint_s = float(np.clip((self.swing_speed - 300.0) / 1500.0, 0.0, 1.0))
            self.trail.append((self.hilt.copy(), self.tip.copy(), glint_s))
            self.prev_tip = self.tip.copy()
            self.prev_hilt = self.hilt.copy()
        else:
            if self.trail:            # drain the slash arc once the swing ends
                self.trail.popleft()
            self.prev_tip = self.prev_hilt = None


# ===========================================================================
# HUD / overlays
# ===========================================================================
def draw_bar(img, x, y, w, h, value, color):
    value = max(0.0, min(1.0, value))
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)


def draw_hud(frame, blades, merged, fps, palette, show_trail):
    h, w = frame.shape[:2]
    x0, y0, pw, ph = 10, 10, 300, 196
    panel = frame[y0:y0 + ph, x0:x0 + pw].copy()
    cv2.addWeighted(np.zeros_like(panel), 0.55, panel, 0.45, 0, panel)
    frame[y0:y0 + ph, x0:x0 + pw] = panel
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (120, 120, 120), 1)

    cv2.putText(frame, "FLAME BLADE", (x0 + 12, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, palette["glint"], 2, cv2.LINE_AA)
    n_lit = sum(1 for b in blades.values() if b.lit)
    head = f"{palette['name']} flame  ({n_lit} lit)" + ("  GREATSWORD!" if merged else "")
    cv2.putText(frame, head, (x0 + 12, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (230, 230, 230), 1, cv2.LINE_AA)

    y = y0 + 74
    for key in ("Left", "Right", "BOTH"):
        b = blades.get(key)
        if b is None or (not b.lit and b.intensity <= 0.02):
            continue
        swing = min(1.0, b.swing_speed / 1400.0)
        state = "LIT" if b.lit else "fading"
        col = (40, 140, 255) if b.lit else (160, 160, 160)
        cv2.putText(frame, f"[{key[:1] if key!='BOTH' else '2H'}] {state}  {int(b.length)}px",
                    (x0 + 12, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        draw_bar(frame, x0 + 150, y, 80, 10, b.intensity, (40, 140, 255))
        draw_bar(frame, x0 + 150, y + 13, 80, 6, swing, (90, 200, 235))
        y += 34

    cv2.putText(frame, f"f color   t trail:{'on' if show_trail else 'off'}   e dbg   c clear",
                (x0 + 12, y0 + ph - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, "q quit  h hud  s skel  space freeze  m mirror",
                (x0 + 12, y0 + ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 120, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)


def draw_flash(frame, blades):
    w = frame.shape[1]
    for b in blades.values():
        if b.flash > 0:
            alpha = b.flash / 0.7
            txt = "DRAW!"
            size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)[0]
            x = (w - size[0]) // 2
            col = (0, int(180 * alpha + 40), int(230 * alpha + 25))
            cv2.putText(frame, txt, (x, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        col, 2, cv2.LINE_AA)
            break


def draw_debug(frame, blades):
    for b in blades.values():
        if b.tip is not None and b.hilt is not None and b.intensity > 0.02:
            p0 = b.hilt.astype(int); p1 = b.tip.astype(int)
            cv2.line(frame, tuple(p0), tuple(p1), (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(frame, tuple(p1), 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(p0), 4, (0, 255, 255), -1, cv2.LINE_AA)


# ===========================================================================
# Main loop
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Set your sword on fire")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    landmarker = hf.build_landmarker()
    cap = hf.open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Grant camera access in "
                 "System Settings > Privacy & Security > Camera, then relaunch.")

    win = "Flame Blade"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    fire = None
    palette_idx = 0
    sparks = TintedSparks(PALETTES[palette_idx]["spark"])
    detectors = {}                   # key -> SwordDetector
    blades = {}                      # key -> Blade   (key in {"Left","Right","BOTH"})
    show_hud, show_skel, frozen, mirror, dbg = True, False, False, not args.no_mirror, False
    show_trail = True
    last_frame = None
    fps_hist = collections.deque(maxlen=30)
    start = time.monotonic()
    t_prev = start
    last_ts_ms = -1
    read_fails = 0
    merged = False
    prev_merged = False

    while True:
        if not frozen:
            ok, frame = cap.read()
            if not ok:
                read_fails += 1
                if read_fails >= 30:
                    print("Camera read failed repeatedly; exiting.", file=sys.stderr)
                    break
                if last_frame is None:
                    cv2.waitKey(5)
                    continue
                frame = last_frame.copy()
            else:
                read_fails = 0
                if mirror:
                    frame = cv2.flip(frame, 1)
                last_frame = frame.copy()
        else:
            frame = last_frame.copy()

        h, w = frame.shape[:2]
        if fire is None:
            fire = hf.FireSystem(w, h, scale=6, bloom=True)
            fire.lut = PALETTES[palette_idx]["lut"]

        now = time.monotonic()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = float(np.mean(fps_hist)) if fps_hist else 0.0
        t_sec = now - start

        if not frozen:
            ts_ms = int(t_sec * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            # --- per-hand grip + prior ---
            seen = set()
            hands_info = []
            n_det = len(result.hand_landmarks) if result.hand_landmarks else 0
            for i in range(n_det):
                label = result.handedness[i][0].category_name
                if label in seen:          # duplicate-label glitch: skip
                    continue
                seen.add(label)
                lm_px = np.array([[p.x * w, p.y * h] for p in result.hand_landmarks[i]],
                                 np.float32)
                grip, prior = grip_and_prior(lm_px)
                hands_info.append((label, grip, prior, hand_scale(lm_px), grip_ok(lm_px)))
                if show_skel:
                    hf.draw_skeleton(frame, lm_px)

            # --- decide two-handed greatsword vs. separate swords ---
            active = {}                    # key -> (grip, prior, scale, grip_ok)
            merged = False
            if len(hands_info) == 2:
                (_, gA, dA, sA, okA), (_, gB, dB, sB, okB) = hands_info
                if two_handed(gA, gB, sA, sB, dA, dB):
                    merged = True
                    mdir = dA + dB
                    mdir = mdir / (np.linalg.norm(mdir) + 1e-6)
                    active["BOTH"] = (0.5 * (gA + gB), mdir, 0.5 * (sA + sB), okA and okB)
            if not merged:
                for label, grip, prior, sc, gok in hands_info:
                    active[label] = (grip, prior, sc, gok)

            apply_merge_transition(merged, prev_merged, blades, detectors)
            prev_merged = merged

            # --- run detector + blade FSM for every known key ---
            for key in set(detectors) | set(active):
                if key not in detectors:
                    detectors[key] = SwordDetector()
                    blades[key] = Blade(key)
                det, bl = detectors[key], blades[key]
                if key in active:
                    grip, prior, sc, gok = active[key]
                    out = det.update(frame, (float(grip[0]), float(grip[1])),
                                     prior, float(sc), t_sec)
                else:
                    out = det.update(frame, None, None, 60.0, t_sec)
                    gok = False
                ignited = bl.update(out["present"], gok, out["hilt"], out["tip"],
                                    out["length"] or 0.0, out["confidence"], dt, now)
                if ignited and bl.hilt is not None:
                    sparks.burst(int(bl.hilt[0]), int(bl.hilt[1]), n=28)

            # --- emit fire for every lit blade into the shared field ---
            for key, bl in blades.items():
                if bl.lit and bl.intensity > 0.02 and bl.tip is not None:
                    base_r = float(np.clip(0.11 * bl.length, 18.0, 70.0))
                    if key == "BOTH":
                        base_r *= 1.25
                    bl.emit(fire, sparks, base_r, 0.45 * base_r)

            fire.update(dt)
            sparks.update(dt)

        out = fire.render(frame, mode="screen")
        sparks.render(out)
        out = render_trails(out, blades, PALETTES[palette_idx]["glint"], show_trail)

        if dbg:
            draw_debug(out, blades)
        if not any(b.lit for b in blades.values()):
            cv2.putText(out, "Grip a sword or stick and hold it up",
                        (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (60, 200, 255), 2, cv2.LINE_AA)
        if show_hud:
            draw_hud(out, blades, merged, fps, PALETTES[palette_idx], show_trail)
        draw_flash(out, blades)

        cv2.imshow(win, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("h"):
            show_hud = not show_hud
        elif key == ord("s"):
            show_skel = not show_skel
        elif key == ord("e"):
            dbg = not dbg
        elif key == ord("f"):
            palette_idx = (palette_idx + 1) % len(PALETTES)
            if fire is not None:
                fire.lut = PALETTES[palette_idx]["lut"]
            sparks.tint = PALETTES[palette_idx]["spark"]
        elif key == ord("t"):
            show_trail = not show_trail
        elif key == ord(" "):
            frozen = not frozen
        elif key == ord("m"):
            mirror = not mirror
            for b in blades.values():        # queued trail coords are pre-flip; drop them
                b.trail.clear()
                b.prev_tip = b.prev_hilt = None
        elif key == ord("c"):
            for d in detectors.values():
                d.reset()
            for b in blades.values():
                b.lit, b.intensity, b.target = False, 0.0, 0.0
                b.prev_tip = b.prev_hilt = None
                b.trail.clear()
            if fire is not None:
                fire.heat[:] = 0.0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
