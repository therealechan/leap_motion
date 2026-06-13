#!/usr/bin/env python3
"""
Magic Hands Fire — conjure fire on your palm with the MacBook camera.

Tracks your hands with MediaPipe HandLandmarker and renders a real flame that
lives on your palm. Snap your fingers to ignite it; open your hand to make it
roar; close a fist to put it out. Bring two lit palms together for a bonfire.

The flame is a GPU-free heat-field simulation (Doom-fire style): a low-res
intensity grid that rises, diffuses, flickers and cools each frame, color-mapped
through a fire gradient with an additive bloom. It runs well above camera frame
rate, so the loop is limited only by hand detection (~30 FPS).

Gestures
    snap fingers   ignite the flame on that palm (snap again = flare)
    open palm      grow the flame toward a roaring blaze
    closed fist    extinguish
    two lit palms close together   merge into a bigger bonfire

Controls (window focused)
    q / ESC  quit          h  toggle HUD         s  toggle hand skeleton
    c        clear flames   space  freeze frame    m  toggle mirror

Run
    python3 hand_fire.py                 # default camera
    python3 hand_fire.py --camera 1
    python3 hand_fire.py --no-mirror
"""

import argparse
import collections
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

# --- MediaPipe hand landmark indices ---------------------------------------
WRIST = 0
THUMB_CMC, THUMB_TIP = 1, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
# (tip, pip) per non-thumb finger, for "is this finger extended" tests.
FINGERS = ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
           (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (9, 10), (10, 11), (11, 12),             # middle
    (13, 14), (14, 15), (15, 16),            # ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm bridge
]


# ===========================================================================
# Fire — palm-anchored heat-field simulation (synthesized from the design
# workflow's measured "Doom fire" prototype: ~79 FPS @720p with bloom).
# ===========================================================================
def _make_fire_lut():
    """256-entry uint8 BGR LUT: black -> ember -> red -> orange -> yellow -> white."""
    stops = [
        (0.00, (0, 0, 0)),
        (0.10, (6, 0, 24)),        # near-black ember (BGR)
        (0.26, (12, 8, 110)),      # deep red
        (0.46, (22, 50, 210)),     # red-orange
        (0.66, (55, 145, 255)),    # orange
        (0.84, (140, 225, 255)),   # yellow
        (1.00, (240, 255, 255)),   # white hot
    ]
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


class FireSystem:
    """One shared heat field. Lit hands emit into it; it rises and cools.

    Per frame:  emit(...) for each lit hand -> update() -> render(frame)
    """

    def __init__(self, out_w, out_h, scale=6, seed=0,
                 cooling=0.020, rise=1.6, bloom=True):
        self.out_w, self.out_h = out_w, out_h
        self.scale = scale
        self.gw = max(1, out_w // scale)
        self.gh = max(1, out_h // scale)
        self.heat = np.zeros((self.gh, self.gw), np.float32)
        self.lut = _make_fire_lut()
        self.rng = np.random.default_rng(seed)
        self.cooling = cooling
        self.rise = rise
        self.bloom = bloom
        self.t = 0
        self.phase = 0.0
        self.noise = self.rng.random((self.gh + 64, self.gw)).astype(np.float32)

    def emit(self, px, py, radius_px=90.0, strength=1.0):
        """Inject heat around palm pixel (px, py) as 3 jittered elongated hot spots."""
        gx, gy = px / self.scale, py / self.scale
        gr = max(1.0, radius_px / self.scale)
        for k in (-0.55, 0.0, 0.55):
            cx = gx + k * gr
            cy = gy + self.rng.uniform(-0.4, 0.4) * gr
            y0 = max(0, int(cy - gr * 1.4)); y1 = min(self.gh, int(cy + gr) + 1)
            x0 = max(0, int(cx - gr * 0.7)); x1 = min(self.gw, int(cx + gr * 0.7) + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            ys = np.arange(y0, y1)[:, None] - cy
            xs = np.arange(x0, x1)[None, :] - cx
            d2 = (xs * xs) / ((gr * 0.7) ** 2) + (ys * ys) / ((gr * 1.4) ** 2)
            disk = np.clip(1.0 - d2, 0.0, 1.0) ** 0.5
            amp = strength * self.rng.uniform(0.8, 1.0)
            self.heat[y0:y1, x0:x1] = np.maximum(self.heat[y0:y1, x0:x1], disk * amp)

    def update(self, dt=1.0 / 30.0):
        """One step: rise + wind + horizontal diffuse + turbulence + cool.

        Advection (rise) and cooling are scaled by dt (normalized to a 30 FPS
        step and clamped) so the flame looks the same regardless of frame rate.
        """
        f = min(max(dt, 1e-3), 0.05) * 30.0     # 1.0 at 30 FPS, clamped to [0.03, 1.5]
        self.t += 1
        self.phase += dt
        wind = 0.8 * np.sin(self.phase * 1.5) + 0.4 * np.sin(self.phase * 3.9)
        M = np.float32([[1, 0, wind], [0, 1, -self.rise * f]])
        up = cv2.warpAffine(self.heat, M, (self.gw, self.gh),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        up = cv2.blur(up, (3, 1))
        off = self.t % 64
        up *= (0.85 + 0.30 * self.noise[off:off + self.gh, :])
        cool = self.cooling * f * (0.4 + 1.2 * self.rng.random(self.heat.shape).astype(np.float32))
        self.heat = np.clip(up - cool, 0.0, 1.0)

    def render(self, frame_bgr, mode="screen"):
        """Color-map + upscale + bloom + composite onto frame. Returns new BGR."""
        idx = (self.heat * 255.0).astype(np.uint8)
        small = cv2.blur(self.lut[idx], (3, 3))
        big = cv2.resize(small, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        if self.bloom:
            dh, dw = max(1, self.out_h // 4), max(1, self.out_w // 4)
            glow = cv2.resize(small, (dw, dh), interpolation=cv2.INTER_LINEAR)
            glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=6)
            glow = cv2.resize(glow, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
            big = cv2.add(big, (glow * 0.6).astype(np.uint8))
        if mode == "add":
            return cv2.add(frame_bgr, big)
        inv = cv2.multiply(cv2.bitwise_not(frame_bgr), cv2.bitwise_not(big),
                           scale=1.0 / 255.0)
        return cv2.bitwise_not(inv)


class SparkSystem:
    """Short-lived bright sparks for the snap-ignite / flare moment."""

    def __init__(self, max_sparks=400):
        self.max = max_sparks
        self.p = np.zeros((0, 6), np.float32)  # x, y, vx, vy, life, maxlife

    def burst(self, x, y, n=26, speed=520.0, up_bias=1.0):
        ang = np.random.uniform(0, 2 * np.pi, n)
        spd = np.random.uniform(0.3, 1.0, n) * speed
        vx = np.cos(ang) * spd
        vy = np.sin(ang) * spd - up_bias * np.random.uniform(120, 340, n)
        life = np.random.uniform(0.35, 0.8, n)
        new = np.stack([np.full(n, x), np.full(n, y), vx, vy, life, life], 1).astype(np.float32)
        self.p = np.vstack([self.p, new])[-self.max:]

    def update(self, dt):
        if len(self.p) == 0:
            return
        dt = min(dt, 0.05)
        self.p[:, 0] += self.p[:, 2] * dt
        self.p[:, 1] += self.p[:, 3] * dt
        self.p[:, 3] += 900.0 * dt          # gravity
        self.p[:, 2] *= 0.96                 # air drag
        self.p[:, 4] -= dt
        self.p = self.p[self.p[:, 4] > 0]

    def render(self, frame):
        for x, y, _, _, life, maxlife in self.p:
            t = max(0.0, min(1.0, life / maxlife))
            col = (int(120 * t), int(200 * t + 40), int(230 * t + 25))  # warm
            cv2.circle(frame, (int(x), int(y)), 2, col, -1, cv2.LINE_AA)


# ===========================================================================
# Snap detection (synthesized from the workflow's tested SnapDetector:
# 8/8 synthetic cases passed, scale/fps invariant, fed normalized landmarks).
# ===========================================================================
class SnapDetector:
    """Detect a finger snap from one normalized (21,3) landmark frame at a time.

    A snap = thumb tip and middle tip pressed together ("loaded"), then the
    middle finger flicks off and snaps DOWN toward the base of the thumb, fast.
    All distances are normalized by the wrist->middle-MCP palm length, so
    thresholds are scale/distance invariant. Pass landmarks=None when the hand
    is lost so the state machine resets cleanly.
    """

    def __init__(self, load_dist=0.55, loaded_base_min=0.5, release_dist=0.85,
                 min_separation_speed=3.0, min_snapdown_speed=6.0,
                 contact_dist=0.55, window=0.22, load_frames=2, debounce=0.40,
                 min_hand_scale=1e-4, max_jump=0.6):
        self.load_dist = load_dist
        self.loaded_base_min = loaded_base_min
        self.release_dist = release_dist
        self.min_separation_speed = min_separation_speed
        self.min_snapdown_speed = min_snapdown_speed
        self.contact_dist = contact_dist
        self.window = window
        self.load_frames = load_frames
        self.debounce = debounce
        self.min_hand_scale = min_hand_scale
        self.max_jump = max_jump
        self.reset(full=True)

    def reset(self, full=False):
        self.state = "idle"
        self.loaded_count = 0
        self.t_release = None
        self.hist = collections.deque(maxlen=6)  # (t, tm, mid_to_base)
        self.prev_centroid = None
        if full:
            self.last_snap_time = -1e9

    @staticmethod
    def _d2(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _rate(self, t, cur, key, sign):
        best = 0.0
        for back in (1, 2):
            if len(self.hist) >= back:
                t0 = self.hist[-back][0]
                v0 = self.hist[-back][key]
                dt = t - t0
                if dt > 1e-4:
                    best = max(best, sign * (cur - v0) / dt)
        return best

    def update(self, landmarks, t):
        if landmarks is None:
            self.reset()
            return False
        lm = np.asarray(landmarks, dtype=np.float32)
        if lm.shape[0] < 21:
            self.reset()
            return False

        scale = self._d2(lm[WRIST], lm[MIDDLE_MCP])
        if scale < self.min_hand_scale:
            self.reset()
            return False

        centroid = lm[list(PALM_IDS), :2].mean(axis=0)
        if self.prev_centroid is not None:
            if self._d2(centroid, self.prev_centroid) / scale > self.max_jump:
                self.reset()
                self.prev_centroid = centroid
                return False
        self.prev_centroid = centroid

        tm = self._d2(lm[THUMB_TIP], lm[MIDDLE_TIP]) / scale
        mid_to_base = self._d2(lm[MIDDLE_TIP], lm[THUMB_CMC]) / scale
        sep_speed = self._rate(t, tm, 1, +1.0)
        snapdown_speed = self._rate(t, mid_to_base, 2, -1.0)
        self.hist.append((t, tm, mid_to_base))

        fired = False
        if self.state == "idle":
            if tm < self.load_dist and mid_to_base > self.loaded_base_min:
                self.loaded_count += 1
                if self.loaded_count >= self.load_frames:
                    self.state = "loaded"
            else:
                self.loaded_count = 0
        elif self.state == "loaded":
            fast_sep = tm > self.release_dist and sep_speed > self.min_separation_speed
            fast_down = snapdown_speed > self.min_snapdown_speed
            if fast_sep or fast_down:
                self.state = "flick"
                self.t_release = t
                fired = self._maybe_fire(t, mid_to_base)
            elif tm > self.load_dist * 1.8:
                self.reset()
        elif self.state == "flick":
            if (t - self.t_release) > self.window:
                self.reset()
            else:
                fired = self._maybe_fire(t, mid_to_base)
        return fired

    def _maybe_fire(self, t, mid_to_base):
        if mid_to_base < self.contact_dist:
            fired = (t - self.last_snap_time) >= self.debounce
            if fired:
                self.last_snap_time = t
            self.reset()
            return fired
        return False


# ===========================================================================
# Per-hand geometry + state
# ===========================================================================
def palm_center(lm_px):
    return lm_px[list(PALM_IDS)].mean(axis=0)


def hand_scale(lm_px):
    return float(np.linalg.norm(lm_px[MIDDLE_MCP] - lm_px[WRIST])) + 1e-6


def fingers_extended(lm_px):
    """Count of index/middle/ring/pinky that are extended (tip farther from wrist than pip)."""
    w = lm_px[WRIST]
    n = 0
    for tip, pip in FINGERS:
        if np.linalg.norm(lm_px[tip] - w) > np.linalg.norm(lm_px[pip] - w):
            n += 1
    return n


def classify_pose(lm_px):
    """Return one of OPEN / FIST / PARTIAL plus the fist_metric used."""
    palm = palm_center(lm_px)
    scale = hand_scale(lm_px)
    tips = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
    fist_metric = float(np.mean([np.linalg.norm(lm_px[t] - palm) for t in tips])) / scale
    ext = fingers_extended(lm_px)
    if fist_metric > 1.30 and ext >= 3:
        return "OPEN", fist_metric
    if fist_metric < 1.15 and ext <= 1:
        return "FIST", fist_metric
    return "PARTIAL", fist_metric


class HandState:
    """Persistent per-hand state across frames, keyed by handedness label."""

    GRACE = 0.8         # seconds to keep a flame alive after losing the hand
    FIST_HOLD = 0.25    # seconds a fist must hold before it extinguishes

    def __init__(self, label):
        self.label = label
        self.lit = False
        self.intensity = 0.0
        self.target = 0.0
        self.palm = None
        self.vel = np.zeros(2, np.float32)
        self.prev_palm = None
        self.scale = 60.0
        self.last_seen = 0.0
        self.visible = True
        self.lost = False   # within grace window after losing tracking
        self.fist_t = 0.0
        self.flash = 0.0    # snap-flash banner timer
        self.pose = "PARTIAL"

    def update_metrics(self, palm, scale, dt, now):
        self.scale = scale
        if self.prev_palm is not None and dt > 1e-3:
            raw = (palm - self.prev_palm) / dt
            self.vel = 0.3 * raw + 0.7 * self.vel
        self.palm = palm
        self.prev_palm = palm.copy()
        self.last_seen = now
        self.visible = True

    def apply_gesture(self, pose, snapped, dt):
        self.pose = pose
        if snapped:
            self.flash = 0.6
            if not self.lit:
                self.lit = True
                self.target = 0.6
            else:
                self.target = 1.0          # snap while lit = flare
            self.fist_t = 0.0
        if self.lit:
            if pose == "OPEN":
                self.target = 1.0
                self.fist_t = 0.0
            elif pose == "FIST":
                self.fist_t += dt
                if self.fist_t >= self.FIST_HOLD:
                    self.target = 0.0
            else:  # PARTIAL: tolerate brief mid-fist flicker; don't fight an extinguish
                self.fist_t = max(0.0, self.fist_t - dt)
                if self.target != 0.0:
                    self.target = max(self.target, 0.5)
        # Ramp intensity toward target.
        rate = 2.5 if self.target < self.intensity else 1.2
        step = rate * dt
        self.intensity += max(-step, min(step, self.target - self.intensity))
        self.intensity = float(np.clip(self.intensity, 0.0, 1.0))
        if self.lit and self.target == 0.0 and self.intensity < 0.03:
            self.lit = False
            self.intensity = 0.0
        self.flash = max(0.0, self.flash - dt)


# ===========================================================================
# Camera / model setup (mirrors lip_tracker.py)
# ===========================================================================
def build_landmarker():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Model not found: {MODEL_PATH}\nDownload it (see README.md).")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def draw_skeleton(frame, lm_px):
    for a, b in HAND_CONNECTIONS:
        pa, pb = lm_px[a].astype(int), lm_px[b].astype(int)
        cv2.line(frame, tuple(pa), tuple(pb), (90, 220, 120), 1, cv2.LINE_AA)
    for p in lm_px.astype(int):
        cv2.circle(frame, tuple(p), 2, (0, 255, 0), -1, cv2.LINE_AA)


def draw_bar(img, x, y, w, h, value, color):
    value = max(0.0, min(1.0, value))
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)


def draw_hud(frame, hands, n_detected, fps, merged):
    h, w = frame.shape[:2]
    x0, y0, pw, ph = 10, 10, 300, 188
    panel = frame[y0:y0 + ph, x0:x0 + pw].copy()
    cv2.addWeighted(np.zeros_like(panel), 0.55, panel, 0.45, 0, panel)
    frame[y0:y0 + ph, x0:x0 + pw] = panel
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (120, 120, 120), 1)

    cv2.putText(frame, "MAGIC HANDS FIRE", (x0 + 12, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 180, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Hands: {n_detected}" + ("   BONFIRE!" if merged else ""),
                (x0 + 12, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)

    y = y0 + 74
    for label in ("Left", "Right"):
        st = hands.get(label)
        tag = f"[{label[0]}]"
        if st is None or (not st.visible and not st.lit):
            cv2.putText(frame, f"{tag} --", (x0 + 12, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1, cv2.LINE_AA)
        else:
            if st.flash > 0:
                state, col = "SNAP!", (0, 215, 255)
            elif st.lit:
                state, col = st.pose if st.pose != "PARTIAL" else "LIT", (40, 140, 255)
            else:
                state, col = "unlit", (160, 160, 160)
            cv2.putText(frame, f"{tag} {state}", (x0 + 12, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            draw_bar(frame, x0 + 120, y, 150, 12, st.intensity, (40, 140, 255))
        y += 30

    cv2.putText(frame, "snap=ignite  open=grow  fist=out",
                (x0 + 12, y0 + ph - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, "q quit  h hud  s skel  c clear  space freeze",
                (x0 + 12, y0 + ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 120, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)


def draw_flash(frame, hands):
    w = frame.shape[1]
    for label, st in hands.items():
        if st.flash > 0:
            alpha = st.flash / 0.6
            txt = f"SNAP -> IGNITE  [{label[0]}]"
            size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            x = (w - size[0]) // 2
            col = (0, int(180 * alpha + 40), int(230 * alpha + 25))
            cv2.putText(frame, txt, (x, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        col, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Conjure fire on your palm")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    landmarker = build_landmarker()
    cap = open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Grant camera access in "
                 "System Settings > Privacy & Security > Camera, then relaunch.")

    win = "Magic Hands Fire"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    fire = None
    sparks = SparkSystem()
    hands = {}                       # label -> HandState
    snappers = {}                    # label -> SnapDetector
    show_hud, show_skel, frozen, mirror = True, False, False, not args.no_mirror
    last_frame = None
    fps_hist = collections.deque(maxlen=30)
    start = time.monotonic()
    t_prev = start
    last_ts_ms = -1               # enforce strictly increasing detect_for_video timestamps
    read_fails = 0
    n_detected = 0
    merged = False

    while True:
        # ---- acquire a frame (tolerate transient read failures) ----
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
                frame = last_frame.copy()     # reuse last good frame for a hiccup
            else:
                read_fails = 0
                if mirror:
                    frame = cv2.flip(frame, 1)
                last_frame = frame.copy()      # keep a clean copy (no overlays)
        else:
            frame = last_frame.copy()

        h, w = frame.shape[:2]
        if fire is None:
            fire = FireSystem(w, h, scale=6, bloom=True)

        now = time.monotonic()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = float(np.mean(fps_hist)) if fps_hist else 0.0
        t_sec = now - start

        if not frozen:
            # ---- detect (strictly-increasing ms timestamp avoids a crash) ----
            ts_ms = int(t_sec * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            seen = set()
            n_detected = len(result.hand_landmarks) if result.hand_landmarks else 0
            for i in range(n_detected):
                label = result.handedness[i][0].category_name
                if label in seen:             # duplicate-label glitch: skip, don't corrupt
                    continue
                seen.add(label)

                hand = result.hand_landmarks[i]
                lm_norm = np.array([[p.x, p.y, p.z] for p in hand], np.float32)
                lm_px = lm_norm[:, :2] * np.array([w, h], np.float32)

                if label not in hands:
                    hands[label] = HandState(label)
                    snappers[label] = SnapDetector()
                st = hands[label]
                if st.lost:                   # re-acquired within grace: hold, then pose drives it
                    st.lost = False
                    st.fist_t = 0.0
                    st.target = st.intensity

                palm = palm_center(lm_px)
                scale = hand_scale(lm_px)
                st.update_metrics(palm, scale, dt, now)
                snapped = snappers[label].update(lm_norm, t_sec)
                pose, _ = classify_pose(lm_px)
                was_lit = st.lit
                st.apply_gesture(pose, snapped, dt)
                if snapped:
                    sparks.burst(int(palm[0]), int(palm[1]),
                                 n=30 if not was_lit else 18)
                if show_skel:
                    draw_skeleton(frame, lm_px)

            # ---- hands not seen this frame: reset snap FSM, hold flame during grace ----
            for label, st in list(hands.items()):
                if label not in seen:
                    snappers[label].update(None, t_sec)
                    st.visible = False
                    st.fist_t = 0.0
                    if st.lit and (now - st.last_seen) < HandState.GRACE:
                        st.lost = True        # keep the flame at its last palm; recover on return
                    else:
                        st.lit = False
                        st.intensity = 0.0
                        st.lost = False

            # ---- emit fire for every lit hand (shared field -> palms near = bonfire) ----
            lit_palms = []
            for st in hands.values():
                if st.lit and st.intensity > 0.02 and st.palm is not None:
                    base = st.palm - st.vel * 0.06    # flame trails the hand
                    radius = 0.9 * st.scale * (0.6 + 0.7 * st.intensity)
                    fire.emit(float(base[0]), float(base[1]),
                              radius_px=radius, strength=0.5 + 0.6 * st.intensity)
                    lit_palms.append((st.palm, st.scale, st.intensity))

            merged = False
            if len(lit_palms) == 2:
                (pa, sa, ia), (pb, sb, ib) = lit_palms
                if np.linalg.norm(pa - pb) < 2.2 * (0.5 * (sa + sb)):
                    mid = 0.5 * (pa + pb)
                    fire.emit(float(mid[0]), float(mid[1]),
                              radius_px=1.1 * (0.5 * (sa + sb)),
                              strength=0.6 + 0.5 * min(1.0, ia + ib))
                    merged = True

            fire.update(dt)
            sparks.update(dt)

        # ---- render (always, so a frozen scene still displays) ----
        out = fire.render(frame, mode="screen")
        sparks.render(out)

        if n_detected == 0 and not any(s.lit for s in hands.values()):
            cv2.putText(out, "Show a hand to the camera, then snap!",
                        (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (60, 200, 255), 2, cv2.LINE_AA)
        if show_hud:
            draw_hud(out, hands, n_detected, fps, merged)
        draw_flash(out, hands)

        cv2.imshow(win, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("h"):
            show_hud = not show_hud
        elif key == ord("s"):
            show_skel = not show_skel
        elif key == ord(" "):
            frozen = not frozen
        elif key == ord("m"):
            mirror = not mirror
        elif key == ord("c"):
            for st in hands.values():
                st.lit, st.intensity, st.target, st.lost = False, 0.0, 0.0, False
            if fire is not None:
                fire.heat[:] = 0.0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
