#!/usr/bin/env python3
"""
Specium Ray (奧特曼十字死光) — fire an Ultraman energy beam from a cross pose.

Cross your forearms into a "+" (one arm vertical and pointing up, the other
horizontal, the two crossing) and a continuous blue-white energy beam blasts out
of the raised hand along the forearm. Hold the pose to keep firing; drop your
arms to stop. Switch beam colors with `f`.

How it works: MediaPipe PoseLandmarker tracks the body; `detect_cross` confirms
the 十字 pose from the forearm geometry (shoulder-width normalized, so it works
at any distance) and gives the muzzle (raised wrist) + beam direction. A `Beam`
state machine ramps a charge while the pose is held and `render_beam` composites
an additive energy beam — white-hot core, blue-white glow + bloom, a pulsing
charge orb, a muzzle flash, streaming particles, and a screen-edge impact.

Controls (window focused)
    q / ESC  quit       h  HUD        s  arm skeleton      e  detector debug
    f        beam color  space  freeze   m  mirror

Run
    python3 specium_ray.py
    python3 specium_ray.py --camera 1
    python3 specium_ray.py --no-mirror
"""

import argparse
import collections
import math
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import hand_fire as hf   # reuse SparkSystem + open_camera

POSE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_full.task")

# --- BlazePose landmark indices (arms) -------------------------------------
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
POSE_ARM_CONNECTIONS = [(L_SH, L_EL), (L_EL, L_WR),
                        (R_SH, R_EL), (R_EL, R_WR), (L_SH, R_SH)]

# Beam color presets (BGR): white-hot core -> signature mid hue -> deep outer -> spark tint.
BEAM_PRESETS = {
    "blue":    dict(core=(255, 248, 235), mid=(255, 220, 90),  outer=(255, 120, 20), spark=(255, 200, 120)),
    "crimson": dict(core=(235, 240, 255), mid=(110, 110, 255), outer=(20, 20, 235),  spark=(120, 130, 255)),
    "gold":    dict(core=(240, 252, 255), mid=(150, 235, 255), outer=(20, 175, 255), spark=(120, 225, 255)),
    "emerald": dict(core=(240, 255, 245), mid=(160, 255, 180), outer=(30, 220, 60),  spark=(130, 250, 160)),
}
BEAM_COLORS = [("Specium", "blue"), ("Crimson", "crimson"),
               ("Gold", "gold"), ("Emerald", "emerald")]
_DS = 4   # glow-buffer downscale (keeps the big soft blurs cheap)


# ===========================================================================
# Cross-pose (十字) detection
# (From the design workflow: 432/432 synthetic crosses fire, 0/24 negatives
# false-fire, side-agnostic, ~21 us/call; PoseLandmarker(full) ~22-28 ms/frame.)
# ===========================================================================
def _seg_intersect(p1, p2, p3, p4):
    p1, p2, p3, p4 = map(lambda a: np.asarray(a, float), (p1, p2, p3, p4))
    r = p2 - p1; s = p4 - p3
    rxs = r[0] * s[1] - r[1] * s[0]
    if abs(rxs) < 1e-9:
        return False, None
    qp = p3 - p1
    t = (qp[0] * s[1] - qp[1] * s[0]) / rxs
    u = (qp[0] * r[1] - qp[1] * r[0]) / rxs
    if 0 <= t <= 1 and 0 <= u <= 1:
        return True, p1 + t * r
    return False, None


def _pt_seg(p, a, b):
    p, a, b = map(lambda x: np.asarray(x, float), (p, a, b))
    ab = b - a; L2 = ab.dot(ab)
    if L2 < 1e-9:
        return float(np.linalg.norm(p - a))
    t = np.clip((p - a).dot(ab) / L2, 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def _geom(e, w):
    """forearm vector, length, angle-from-up (deg), angle-from-horizontal (deg)."""
    v = np.asarray(w, float) - np.asarray(e, float)
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return v, 0.0, 90.0, 90.0
    u = v / L
    up = float(np.degrees(np.arccos(np.clip(-u[1], -1, 1))))     # 0 = straight up (-y)
    h = float(np.degrees(np.arccos(np.clip(abs(u[0]), -1, 1))))  # 0 = horizontal
    return v, L, up, h


def detect_cross(landmarks_px, shoulder_w=None, vis=None,
                 vert_up_max_deg=35.0, horiz_max_deg=35.0,
                 wrist_above_elbow_min=0.20, min_arm_len=0.45,
                 cross_gap_max=0.45, vis_thresh=0.5):
    """Specium (十字) detector. Returns dict(firing, muzzle, dir, cross_pt, conf, reason).

    landmarks_px: (33, 2|3) pixels (+y DOWN). shoulder_w px (auto if None).
    vis: (33,) optional visibilities. Side-agnostic (selfie-mirror safe).
    """
    lm = np.asarray(landmarks_px, float)
    out = {"firing": False, "muzzle": None, "dir": None, "cross_pt": None,
           "conf": 0.0, "reason": ""}
    need = [L_SH, R_SH, L_EL, R_EL, L_WR, R_WR]
    if lm.shape[0] < 33:
        out["reason"] = "too few landmarks"; return out
    if vis is not None:
        vis = np.asarray(vis, float)
        if any(vis[i] < vis_thresh for i in need):
            out["reason"] = "low visibility"; return out
    if shoulder_w is None:
        shoulder_w = float(np.linalg.norm(lm[L_SH, :2] - lm[R_SH, :2]))
    if shoulder_w < 1e-3:
        out["reason"] = "degenerate shoulder width"; return out
    sw = shoulder_w
    L_e, L_w = lm[L_EL, :2], lm[L_WR, :2]
    R_e, R_w = lm[R_EL, :2], lm[R_WR, :2]
    _, Ll, Lup, Lh = _geom(L_e, L_w)
    _, Rl, Rup, Rh = _geom(R_e, R_w)
    Lab = (L_e[1] - L_w[1]) / sw      # wrist above elbow (>0)
    Rab = (R_e[1] - R_w[1]) / sw
    Lvert = Lup <= vert_up_max_deg and Lab >= wrist_above_elbow_min
    Rvert = Rup <= vert_up_max_deg and Rab >= wrist_above_elbow_min
    Lhorz = Lh <= horiz_max_deg
    Rhorz = Rh <= horiz_max_deg
    cands = []
    if Lvert and Rhorz:
        cands.append(("L", Lup))
    if Rvert and Lhorz:
        cands.append(("R", Rup))
    if not cands:
        out["reason"] = "no vert+horiz pair"; return out
    if Ll / sw < min_arm_len or Rl / sw < min_arm_len:
        out["reason"] = "forearm too short"; return out
    cands.sort(key=lambda c: c[1])
    side = cands[0][0]
    if side == "L":
        v_e, v_w, h_e, h_w, vup, hh = L_e, L_w, R_e, R_w, Lup, Rh
    else:
        v_e, v_w, h_e, h_w, vup, hh = R_e, R_w, L_e, L_w, Rup, Lh
    hit, xpt = _seg_intersect(v_e, v_w, h_e, h_w)
    if hit:
        cross_pt, gap_n = xpt, 0.0
    else:
        gap = min(_pt_seg(v_e, h_e, h_w), _pt_seg(v_w, h_e, h_w),
                  _pt_seg(h_e, v_e, v_w), _pt_seg(h_w, v_e, v_w))
        gap_n = gap / sw
        cross_pt = 0.5 * (0.5 * (v_e + v_w) + 0.5 * (h_e + h_w))
        if gap_n > cross_gap_max:
            out["reason"] = "forearms not crossing"; return out
    muzzle = v_w.copy()
    bdir = v_w - v_e
    n = np.linalg.norm(bdir)
    bdir = bdir / n if n > 1e-6 else np.array([0., -1.])
    conf = float(np.clip(
        0.34 * np.clip(1 - vup / vert_up_max_deg, 0, 1)
        + 0.33 * np.clip(1 - hh / horiz_max_deg, 0, 1)
        + 0.33 * (1.0 if hit else np.clip(1 - gap_n / cross_gap_max, 0, 1)), 0, 1))
    out.update(firing=True, muzzle=(float(muzzle[0]), float(muzzle[1])),
               dir=(float(bdir[0]), float(bdir[1])),
               cross_pt=(float(cross_pt[0]), float(cross_pt[1])),
               conf=conf, reason="fire side=" + side)
    return out


# ===========================================================================
# Beam rendering — additive Specium energy ray
# (From the design workflow: layered crisp body + one 1/4-res glow accumulator;
# ~46-75 FPS @720p.)
# ===========================================================================
def _ray_exit(mx, my, dx, dy, w, h):
    ts = []
    if dx > 1e-6:  ts.append((w - 1 - mx) / dx)
    if dx < -1e-6: ts.append((0 - mx) / dx)
    if dy > 1e-6:  ts.append((h - 1 - my) / dy)
    if dy < -1e-6: ts.append((0 - my) / dy)
    ts = [t for t in ts if t > 0]
    t = min(ts) if ts else math.hypot(w, h)
    return mx + dx * t, my + dy * t


def emit_beam_sparks(sparks, muzzle, direction, charge, count_scale=1.0):
    """Spawn tinted particles streaking forward along the beam (reuses SparkSystem)."""
    mx, my = float(muzzle[0]), float(muzzle[1])
    d = np.array(direction, np.float32)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    dx, dy = float(d[0] / n), float(d[1] / n)
    perp = (-dy, dx)
    k = int((3 + 9 * float(np.clip(charge, 0, 1))) * count_scale)
    if k <= 0:
        return
    sparks.burst(mx, my, n=k, speed=10.0, up_bias=0.0)   # placeholder velocities
    m = min(k, len(sparks.p))
    if m == 0:
        return
    new = sparks.p[-m:]                                    # the freshly-added rows
    off = np.random.uniform(-1, 1, m) * 14.0
    new[:, 0] = mx + perp[0] * off
    new[:, 1] = my + perp[1] * off
    along = np.random.uniform(0.55, 1.0, m) * (600 + 500 * charge)
    side = np.random.uniform(-1, 1, m) * 90.0
    new[:, 2] = dx * along + perp[0] * side
    new[:, 3] = dy * along + perp[1] * side
    new[:, 4] = np.random.uniform(0.18, 0.45, m)
    new[:, 5] = new[:, 4]
    sparks.p[-m:] = new


def _render_sparks_tinted(layer, sparks, col):
    if len(sparks.p) == 0:
        return
    b, g, r = col
    for x, y, vx, vy, life, maxlife in sparks.p:
        tt = max(0.0, min(1.0, life / maxlife))
        sp = math.hypot(vx, vy) + 1e-6
        L = min(22.0, sp * 0.02)
        c = (int(b * tt), int(g * tt), int(r * tt))
        cv2.line(layer, (int(x - vx / sp * L), int(y - vy / sp * L)),
                 (int(x), int(y)), c, 2, cv2.LINE_AA)
        wv = int(180 + 75 * tt)
        cv2.circle(layer, (int(x), int(y)), 2, (wv, wv, wv), -1, cv2.LINE_AA)


def render_beam(frame, muzzle, direction, charge, color="blue", sparks=None, t=0.0):
    """Continuous Specium energy beam muzzle->screen edge. Returns a new BGR array."""
    h, w = frame.shape[:2]
    P = BEAM_PRESETS.get(color, BEAM_PRESETS["blue"])
    core_c, mid_c, outer_c, spark_c = P["core"], P["mid"], P["outer"], P["spark"]
    d = np.array(direction, np.float32)
    nn = np.linalg.norm(d)
    if nn < 1e-6:
        return frame
    d = d / nn
    dx, dy = float(d[0]), float(d[1])
    mx, my = float(muzzle[0]), float(muzzle[1])
    mx = float(np.clip(mx, 1.0, w - 2)); my = float(np.clip(my, 1.0, h - 2))  # keep muzzle on-screen
    ex, ey = _ray_exit(mx, my, dx, dy, w, h)
    beam_len = math.hypot(ex - mx, ey - my)
    charge = float(np.clip(charge, 0.0, 1.0))
    flick = 0.82 + 0.12 * math.sin(t * 41.0) + 0.06 * math.sin(t * 97.0 + 1.3)
    ws = (0.85 + 0.35 * charge) * flick

    # --- crisp body: outer / mid / white-hot core ---
    beam = np.zeros_like(frame)
    nseg = 26
    pts = [(mx + dx * (beam_len * i / nseg), my + dy * (beam_len * i / nseg))
           for i in range(nseg + 1)]
    outer_w, mid_w, core_w = 42 * ws, 21 * ws, 7 * ws
    rng_t = t * 13.0
    for i in range(nseg):
        p0, p1 = pts[i], pts[i + 1]
        wob = 1.0 + 0.18 * math.sin(rng_t + i * 1.7) + 0.10 * math.sin(rng_t * 2.3 + i)
        taper = 1.0 - 0.22 * (i / nseg)
        cv2.line(beam, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), outer_c,
                 max(1, int(outer_w * wob * taper)), cv2.LINE_AA)
    for i in range(nseg):
        p0, p1 = pts[i], pts[i + 1]
        wob = 1.0 + 0.15 * math.sin(rng_t * 1.5 + i * 2.1)
        cv2.line(beam, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), mid_c,
                 max(1, int(mid_w * wob)), cv2.LINE_AA)
    cv2.line(beam, (int(mx), int(my)), (int(ex), int(ey)), core_c,
             max(1, int(core_w)), cv2.LINE_AA)

    # --- single low-res glow accumulator: orb + muzzle flash + impact + beam halo ---
    gw, gh = max(1, w // _DS), max(1, h // _DS)
    glow = np.zeros((gh, gw, 3), np.uint8)

    def gc(cx, cy, rad, col):
        cv2.circle(glow, (int(cx / _DS), int(cy / _DS)), max(1, int(rad / _DS)),
                   col, -1, cv2.LINE_AA)

    orb_r = (14 + 30 * charge) * (0.92 + 0.16 * math.sin(t * 23))
    gc(mx, my, orb_r, mid_c); gc(mx, my, orb_r * 0.55, core_c)            # charge orb
    fr = orb_r * (1.0 + 0.4 * charge) * (0.9 + 0.25 * math.sin(t * 33))
    gc(mx, my, fr, core_c)                                                # muzzle flash
    imp_r = 40 + 44 * charge
    gc(ex, ey, imp_r, mid_c); gc(ex, ey, imp_r * 0.5, core_c)            # impact bloom
    glow = cv2.add(glow, cv2.resize(beam, (gw, gh), interpolation=cv2.INTER_LINEAR))
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=4.0)
    glow_big = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)

    # --- composite (all additive: beam only adds light) ---
    out = cv2.add(frame, beam)
    out = cv2.add(out, cv2.convertScaleAbs(glow_big, alpha=1.3))
    if sparks is not None:
        beam[:] = 0
        _render_sparks_tinted(beam, sparks, spark_c)
        out = cv2.add(out, beam)
    return out


# ===========================================================================
# Beam state machine — continuous fire while the cross pose is held
# ===========================================================================
class Beam:
    CONFIRM = 3            # cross frames before charging starts
    GRACE = 0.30          # keep firing through a brief pose dropout
    CHARGE_RATE = 2.5     # per second (full charge ~0.4 s)
    FADE_RATE = 3.2       # per second
    FIRE_THRESH = 0.85
    EMA_POS = 0.4
    EMA_DIR = 0.35

    def __init__(self):
        self.state = "idle"
        self.charge = 0.0
        self.confirm = 0
        self.last_seen = -1e9
        self.muzzle = None
        self.dir = None
        self.flash = 0.0
        self.sparks = hf.SparkSystem(600)

    def update(self, cross, dt, now):
        detected = cross is not None and cross.get("firing")
        if detected:
            raw_m = np.array(cross["muzzle"], np.float32)
            raw_d = np.array(cross["dir"], np.float32)
            if self.muzzle is None:
                self.muzzle, self.dir = raw_m, raw_d
            else:
                self.muzzle = (1 - self.EMA_POS) * self.muzzle + self.EMA_POS * raw_m
                nd = (1 - self.EMA_DIR) * self.dir + self.EMA_DIR * raw_d
                n = np.linalg.norm(nd)
                self.dir = nd / n if n > 1e-6 else self.dir
            self.last_seen = now
        in_grace = (now - self.last_seen) <= self.GRACE

        if self.state == "idle":
            self.confirm = self.confirm + 1 if detected else 0
            self.charge = 0.0
            if self.confirm >= self.CONFIRM:
                self.state = "charging"
        elif self.state == "charging":
            if detected or in_grace:
                self.charge = min(1.0, self.charge + self.CHARGE_RATE * dt)
                if self.charge >= self.FIRE_THRESH and (detected or in_grace):
                    self.state = "firing"; self.flash = 0.6
            else:
                self.state = "fading"
        elif self.state == "firing":
            if detected or in_grace:
                self.charge = min(1.0, self.charge + self.CHARGE_RATE * dt)
            else:
                self.state = "fading"
        elif self.state == "fading":
            if detected:
                self.state = "charging"
            else:
                self.charge = max(0.0, self.charge - self.FADE_RATE * dt)
                if self.charge <= 0.0:
                    self.state = "idle"
                    self.confirm = 0
                    self.muzzle = self.dir = None

        if self.charge > 0.05 and self.muzzle is not None and self.dir is not None:
            emit_beam_sparks(self.sparks, self.muzzle, self.dir, self.charge)
        self.sparks.update(dt)
        self.flash = max(0.0, self.flash - dt)

    def render(self, frame, color, t):
        if self.charge < 0.03 or self.muzzle is None or self.dir is None:
            return frame
        return render_beam(frame, self.muzzle, self.dir, self.charge,
                           color, self.sparks, t)


# ===========================================================================
# Camera / model setup + overlays
# ===========================================================================
def build_pose_landmarker():
    if not os.path.exists(POSE_MODEL):
        sys.exit(f"Model not found: {POSE_MODEL}\nDownload pose_landmarker_full.task (see README.md).")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_pose_overlay(frame, pts, vis, cross, debug):
    for a, b in POSE_ARM_CONNECTIONS:
        if vis[a] >= 0.5 and vis[b] >= 0.5:
            cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)),
                     (90, 220, 120), 2, cv2.LINE_AA)
    for i in (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR):
        if vis[i] >= 0.5:
            cv2.circle(frame, tuple(pts[i].astype(int)), 4, (0, 255, 0), -1, cv2.LINE_AA)
    if debug and cross is not None and cross.get("firing"):
        m = cross["muzzle"]; cp = cross["cross_pt"]; dd = cross["dir"]
        cv2.circle(frame, (int(m[0]), int(m[1])), 10, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (int(cp[0]), int(cp[1])), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(frame, (int(m[0]), int(m[1])),
                        (int(m[0] + dd[0] * 90), int(m[1] + dd[1] * 90)),
                        (255, 255, 0), 2, cv2.LINE_AA)


def draw_bar(img, x, y, w, h, value, color):
    value = max(0.0, min(1.0, value))
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)


def draw_hud(frame, beam, cross_live, color_name, color, fps):
    h, w = frame.shape[:2]
    x0, y0, pw, ph = 10, 10, 300, 150
    panel = frame[y0:y0 + ph, x0:x0 + pw].copy()
    cv2.addWeighted(np.zeros_like(panel), 0.55, panel, 0.45, 0, panel)
    frame[y0:y0 + ph, x0:x0 + pw] = panel
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (120, 120, 120), 1)

    cv2.putText(frame, "SPECIUM RAY", (x0 + 12, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color["core"], 2, cv2.LINE_AA)
    pose_txt, pose_col = ("Pose: CROSS", (90, 230, 120)) if cross_live else ("Pose: --", (140, 140, 140))
    cv2.putText(frame, pose_txt, (x0 + 12, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, pose_col, 1, cv2.LINE_AA)
    state = beam.state.upper()
    scol = (90, 230, 255) if beam.state == "firing" else (200, 200, 200)
    cv2.putText(frame, f"{state}   {color_name}", (x0 + 12, y0 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, scol, 1, cv2.LINE_AA)
    cv2.putText(frame, "charge", (x0 + 12, y0 + 96), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (210, 210, 210), 1, cv2.LINE_AA)
    draw_bar(frame, x0 + 90, y0 + 86, 180, 12, beam.charge, color["mid"])

    cv2.putText(frame, "f color   s skel   e dbg",
                (x0 + 12, y0 + ph - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, "q quit  h hud  space freeze  m mirror",
                (x0 + 12, y0 + ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 120, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)


def draw_flash(frame, beam, color, clock):
    if beam.flash <= 0 and beam.state != "firing":
        return
    w = frame.shape[1]
    alpha = beam.flash / 0.6 if beam.flash > 0 else (0.6 + 0.4 * math.sin(clock * 12))
    txt = "SPECIUM!"
    size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
    x = (w - size[0]) // 2
    col = tuple(int(c * max(0.3, min(1.0, alpha))) for c in color["mid"])
    cv2.putText(frame, txt, (x, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Fire an Ultraman Specium Ray from a cross pose")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    landmarker = build_pose_landmarker()
    cap = hf.open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Grant camera access in "
                 "System Settings > Privacy & Security > Camera, then relaunch.")

    win = "Specium Ray"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    beam = Beam()
    palette_idx = 0
    show_hud, show_skel, frozen, mirror, dbg = True, False, False, not args.no_mirror, False
    last_frame = None
    pose_pts = pose_vis = cross = None
    fps_hist = collections.deque(maxlen=30)
    start = time.monotonic()
    t_prev = start
    last_ts_ms = -1
    read_fails = 0
    anim_t = 0.0          # effect clock; only advances when not frozen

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
        now = time.monotonic()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = float(np.mean(fps_hist)) if fps_hist else 0.0
        t_sec = now - start

        if not frozen:
            anim_t += dt
            ts_ms = int(t_sec * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            cross = None
            pose_pts = pose_vis = None
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                pose_pts = np.array([[p.x * w, p.y * h] for p in lms], np.float32)
                pose_vis = np.array([p.visibility for p in lms], np.float32)
                sw = float(np.linalg.norm(pose_pts[L_SH] - pose_pts[R_SH]))
                cross = detect_cross(pose_pts, sw, pose_vis)

            beam.update(cross, dt, now)

        color_name, color_key = BEAM_COLORS[palette_idx]
        color = BEAM_PRESETS[color_key]
        out = beam.render(frame, color_key, anim_t)

        if (show_skel or dbg) and pose_pts is not None:
            draw_pose_overlay(out, pose_pts, pose_vis, cross, dbg)
        if beam.charge < 0.05 and not (cross and cross.get("firing")):
            cv2.putText(out, "Cross your arms into a +  to fire",
                        (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (60, 200, 255), 2, cv2.LINE_AA)
        if show_hud:
            draw_hud(out, beam, bool(cross and cross.get("firing")), color_name, color, fps)
        draw_flash(out, beam, color, anim_t)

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
            palette_idx = (palette_idx + 1) % len(BEAM_COLORS)
        elif key == ord(" "):
            frozen = not frozen
        elif key == ord("m"):
            mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
