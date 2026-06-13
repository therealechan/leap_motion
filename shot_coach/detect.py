#!/usr/bin/env python3
"""Ball detection + rim calibration.

The ball is a small, fast, often motion-blurred object on a fixed camera. We
detect it two ways and let the caller pick the better signal per frame:

  1. MediaPipe Tasks ``ObjectDetector`` (EfficientDet-Lite2). COCO ships a
     "sports ball" class; in practice it is reliable when the ball is large and
     sharp, and silent when it is a blur.
  2. A classical HSV + minEnclosingCircle fallback tuned for a basketball's
     orange. Cheap, scale invariant, and catches the blurry frames the network
     misses. ``BallDetector`` falls through to it automatically.

The rim, by contrast, is a *static* object: on a tripod-mounted camera it never
moves, so it is solved once by calibration (manual clicks, an approximate
auto-detector, or a saved JSON file) rather than detected per frame.

Coordinate convention (shared with the rest of the package): image pixels,
origin top-left, +x right, +y DOWN. A ball going up has decreasing ``cy``.

Public API:
    BallDetector                  per-frame ball detection (detector + fallback)
    detect_ball_color(...)        standalone HSV color detector -> BallObs|None
    load_calibration / save_calibration   RimModel <-> JSON on disk
    auto_detect_rim(frames)       best-effort, approximate rim finder
    calibrate_interactive(...)    click the rim edges in an OpenCV window
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import cv2
import numpy as np

# MediaPipe Tasks API (mp.solutions is not available in this build), matching
# the house style of hand_fire.py / lip_tracker.py.
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import config as C, types as T


# ===========================================================================
# Ball detection — MediaPipe ObjectDetector with an HSV color fallback
# ===========================================================================
class BallDetector:
    """Detect the basketball in a single frame.

    Wraps an EfficientDet-Lite2 ``ObjectDetector`` and, when it comes up empty
    (the common case for a fast, blurry ball), falls back to ``detect_ball_color``.
    Construction never raises on a missing/bad model: if the detector cannot be
    built we set ``self.ok = False`` and run color-only so the whole pipeline can
    still degrade gracefully.

    In ``running_mode="video"`` we call ``detect_for_video`` with a strictly
    increasing millisecond timestamp (tracked in ``self._last_ts`` the same way
    hand_fire.py does); MediaPipe crashes on a non-monotonic video timestamp.
    In ``"image"`` mode each frame is independent and we call ``detect``.
    """

    def __init__(self, object_model_path=C.OBJECT_MODEL_PATH,
                 min_score=C.DEFAULT_BALL_SCORE, use_color_fallback=True,
                 running_mode="video"):
        self.model_path = object_model_path
        self.min_score = float(min_score)
        self.use_color_fallback = bool(use_color_fallback)
        self.running_mode = running_mode if running_mode in ("video", "image") else "video"
        self.detector = None
        self.ok = False                 # True only when ObjectDetector is live
        self._last_ts = -1              # strictly-increasing ms guard (video mode)

        if object_model_path and os.path.exists(object_model_path):
            try:
                mode = (vision.RunningMode.VIDEO if self.running_mode == "video"
                        else vision.RunningMode.IMAGE)
                options = vision.ObjectDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=object_model_path),
                    running_mode=mode,
                    # Restrict to the ball class ON-DEVICE. Without this, max_results
                    # ranks across all 80 COCO classes, so the shooter ("person",
                    # ~0.9 score) and other people evict the small, lower-scoring ball
                    # before our post-filter ever sees it -- the ball would silently
                    # vanish in exactly the crowded frames the network should handle.
                    category_allowlist=list(C.SPORTS_BALL_LABELS),
                    score_threshold=self.min_score,
                    max_results=8,
                )
                self.detector = vision.ObjectDetector.create_from_options(options)
                self.ok = True
            except Exception:
                # Bad/corrupt model, unsupported op, etc. -> color-only.
                self.detector = None
                self.ok = False

    # -- main entry ---------------------------------------------------------
    def detect(self, frame_bgr, frame_idx: int, t: float) -> Optional[T.BallObs]:
        """Return the best ball detection in ``frame_bgr`` (or None).

        Tries the network first (highest-score "sports ball" >= min_score),
        then the HSV color fallback when enabled.
        """
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return None

        obs = self._detect_object(frame_bgr, frame_idx, t) if self.ok else None
        if obs is not None:
            return obs
        if self.use_color_fallback:
            return detect_ball_color(frame_bgr, frame_idx, t)
        return None

    # -- network branch -----------------------------------------------------
    def _detect_object(self, frame_bgr, frame_idx: int, t: float) -> Optional[T.BallObs]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        try:
            if self.running_mode == "video":
                ts_ms = int(t * 1000)
                if ts_ms <= self._last_ts:        # enforce monotonic video clock
                    ts_ms = self._last_ts + 1
                self._last_ts = ts_ms
                result = self.detector.detect_for_video(mp_image, ts_ms)
            else:
                result = self.detector.detect(mp_image)
        except Exception:
            return None

        best = None
        best_score = -1.0
        for det in (result.detections or []):
            for cat in det.categories:
                name = (cat.category_name or "").lower()
                if name in C.SPORTS_BALL_LABELS and cat.score >= self.min_score:
                    if cat.score > best_score:
                        best_score = float(cat.score)
                        best = det
                    break  # one category per box is enough to keep it
        if best is None:
            return None

        bb = best.bounding_box
        cx = bb.origin_x + bb.width / 2.0
        cy = bb.origin_y + bb.height / 2.0
        r = max(bb.width, bb.height) / 2.0
        return T.BallObs(frame=frame_idx, t=float(t), cx=float(cx), cy=float(cy),
                         r=float(r), score=float(best_score), source="detector")

    def close(self):
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None
        self.ok = False


# ---------------------------------------------------------------------------
# HSV color fallback
# ---------------------------------------------------------------------------
# A basketball's orange sits at a low hue in OpenCV's 0-179 H scale. We keep S/V
# floors fairly high to reject skin, wood floors and warm lighting. Two contours
# are scored on circularity and a plausible radius; the most ball-like wins.
_BALL_H_LO, _BALL_H_HI = 5, 25
_BALL_S_MIN, _BALL_V_MIN = 110, 70   # high saturation rejects pale wood floors & skin
_BALL_MIN_CIRC = 0.70                # area / enclosing-circle area
_BALL_MIN_SOLIDITY = 0.85            # area / convex-hull area (rejects ragged jersey blobs)


def detect_ball_color(frame_bgr, frame_idx: int, t: float) -> Optional[T.BallObs]:
    """Detect an orange, roughly circular blob via HSV thresholding.

    Returns a ``BallObs(source="color")`` for the most ball-like blob, or None.
    Scale invariant: the plausible-radius band is derived from the frame size,
    and the winner is chosen by circularity (area vs. its enclosing circle).
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None

    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([_BALL_H_LO, _BALL_S_MIN, _BALL_V_MIN], np.uint8)
    hi = np.array([_BALL_H_HI, 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lo, hi)

    # Morphological clean: close holes (the printed seams/logo) then drop specks.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # A basketball spans a small slice of the frame; bound the radius generously.
    r_min = max(3.0, 0.004 * min(w, h))
    r_max = 0.20 * min(w, h)

    best = None          # (score, cx, cy, r, circularity)
    for cnt in contours:
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if r < r_min or r > r_max:
            continue
        area = cv2.contourArea(cnt)
        circle_area = np.pi * r * r
        if circle_area <= 1e-6:
            continue
        circularity = area / circle_area        # 1.0 = perfect disk fill
        if circularity < _BALL_MIN_CIRC:        # reject elongated / hollow blobs
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 1e-6 else 0.0
        if solidity < _BALL_MIN_SOLIDITY:       # reject ragged jersey / court patches
            continue
        # Prefer round + solid + reasonably large; circularity dominates.
        score = circularity + 0.15 * solidity + 0.20 * min(1.0, r / r_max)
        if best is None or score > best[0]:
            best = (score, float(cx), float(cy), float(r), float(circularity))

    if best is None:
        return None

    _, cx, cy, r, circ = best
    # Map circularity into a [0,1] confidence over the accepted band.
    conf = float(np.clip((circ - _BALL_MIN_CIRC) / (1.0 - _BALL_MIN_CIRC), 0.0, 1.0))
    return T.BallObs(frame=frame_idx, t=float(t), cx=cx, cy=cy, r=r,
                     score=conf, source="color")


# ===========================================================================
# Rim calibration — load / save / auto / interactive
# ===========================================================================
def save_calibration(path: str, rim: T.RimModel) -> None:
    """Write a RimModel to JSON (keys: cx, cy, width, backboard, px_per_ft,
    camera_view, source)."""
    bb = rim.backboard
    data = {
        "cx": float(rim.cx),
        "cy": float(rim.cy),
        "width": float(rim.width),
        "backboard": [float(v) for v in bb] if bb is not None else None,
        "px_per_ft": (float(rim.px_per_ft) if rim.px_per_ft is not None else None),
        "camera_view": rim.camera_view,
        "source": rim.source,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_calibration(path: str) -> T.RimModel:
    """Read a RimModel from JSON. ``px_per_ft`` defaults to
    ``width / C.RIM_DIAMETER_FT`` when absent/null."""
    with open(path, "r") as f:
        d = json.load(f)

    width = float(d["width"])
    ppf = d.get("px_per_ft", None)
    if ppf is None:
        ppf = width / C.RIM_DIAMETER_FT if width > 0 else None

    bb = d.get("backboard", None)
    backboard = tuple(float(v) for v in bb) if bb is not None else None

    return T.RimModel(
        cx=float(d["cx"]),
        cy=float(d["cy"]),
        width=width,
        backboard=backboard,
        px_per_ft=(float(ppf) if ppf is not None else None),
        camera_view=d.get("camera_view", C.DEFAULT_CAMERA_VIEW),
        source=d.get("source", "manual"),
    )


def auto_detect_rim(frames: "List[np.ndarray]") -> Optional[T.RimModel]:
    """Best-effort, *approximate* rim finder. Returns a RimModel(source="auto")
    or None when nothing confident is found.

    Heuristic, single-camera, no learning:
      1. Median-blend the frames so transient players/ball wash out and the
         static rig (backboard, rim) survives.
      2. Look in the UPPER portion of the image for the backboard: the largest
         bright, roughly rectangular contour.
      3. Look for the rim as an orange/red horizontal blob just under the
         backboard's lower edge; its width gives the rim opening, its centroid
         gives (cx, cy). Without a backboard we take the widest orange band in
         the top third of the frame.

    This is intentionally conservative -- prefer returning None over a wrong
    calibration -- and is meant as a starting point a user can confirm or
    replace with ``calibrate_interactive``.
    """
    if not frames:
        return None
    valid = [f for f in frames if f is not None and getattr(f, "size", 0) > 0]
    if not valid:
        return None

    # 1. Static-scene estimate: median over a handful of frames.
    H, W = valid[0].shape[:2]
    sample = valid[: min(len(valid), 15)]
    try:
        bg = np.median(np.stack(sample, axis=0), axis=0).astype(np.uint8)
    except Exception:
        bg = valid[0]

    upper = bg[: int(0.55 * H)]          # rim + backboard live up top

    # 2. Backboard: a large, bright, rectangular contour in the upper region.
    backboard = None              # (x, y, w, h) in full-image coords
    gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bb = None       # (area, x, y, w, h)
    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if bw < 0.10 * W or bh < 0.05 * H:        # too small to be a backboard
            continue
        if bw > 0.90 * W:                          # whole-frame glare, not a board
            continue
        aspect = bw / float(bh + 1e-6)
        if not (0.8 <= aspect <= 4.0):             # backboards are wider than tall
            continue
        fill = cv2.contourArea(cnt) / float(area + 1e-6)
        if fill < 0.55:                            # not rectangular enough
            continue
        if best_bb is None or area > best_bb[0]:
            best_bb = (area, x, y, bw, bh)
    if best_bb is not None:
        _, x, y, bw, bh = best_bb
        backboard = (float(x), float(y), float(bw), float(bh))

    # 3. Rim: orange/red horizontal band, just under the backboard if we have one.
    if backboard is not None:
        bx, by, bw, bh = backboard
        y0 = int(by + 0.55 * bh)
        y1 = min(H, int(by + bh + 0.6 * bh))
        x0 = max(0, int(bx - 0.10 * bw))
        x1 = min(W, int(bx + bw + 0.10 * bw))
    else:
        y0, y1 = 0, int(0.40 * H)                  # widest orange band up top
        x0, x1 = 0, W
    if y1 <= y0 + 2 or x1 <= x0 + 2:
        return None

    roi = bg[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Rims are usually orange but sometimes painted red; accept both ends of H.
    m1 = cv2.inRange(hsv, np.array([0, 70, 60], np.uint8),
                     np.array([20, 255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 70, 60], np.uint8),
                     np.array([179, 255, 255], np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k2, iterations=1)

    cnts2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_rim = None      # (width, cx, cy)
    for cnt in cnts2:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw < 0.04 * W:                          # too narrow to be the hoop
            continue
        if rh > 1.5 * rw:                          # rims read wide, not tall
            continue
        cx = x0 + rx + rw / 2.0
        cy = y0 + ry + rh / 2.0
        if best_rim is None or rw > best_rim[0]:
            best_rim = (float(rw), float(cx), float(cy))

    if best_rim is None:
        return None

    width, cx, cy = best_rim
    if width <= 0:
        return None
    return T.RimModel(
        cx=cx, cy=cy, width=width,
        backboard=backboard,
        px_per_ft=width / C.RIM_DIAMETER_FT,
        camera_view=C.DEFAULT_CAMERA_VIEW,
        source="auto",
    )


def calibrate_interactive(video_path: str, frame_index: int = 0) -> T.RimModel:
    """Open a window on one frame and let the user click the rim, returning a
    RimModel(source="manual").

    Clicks (in order):
        1. LEFT rim edge
        2. RIGHT rim edge      -> width = |dx|, center = midpoint of the two
        3. (optional) backboard top-left corner
        4. (optional) backboard bottom-right corner
    Keys:  ENTER/SPACE accept,  r reset clicks,  ESC/q cancel.

    Cannot run headless (needs a display) -- that is expected; it is the manual
    escape hatch when ``auto_detect_rim`` is not confident.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(
            f"Could not read frame {frame_index} from {video_path}")

    clicks: List[tuple] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((float(x), float(y)))

    win = "Calibrate rim  (1:L edge  2:R edge  3-4:backboard  ENTER=ok  r=reset  ESC=cancel)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    prompts = [
        "Click the LEFT rim edge",
        "Click the RIGHT rim edge",
        "Optional: click backboard TOP-LEFT (or ENTER to finish)",
        "Optional: click backboard BOTTOM-RIGHT (or ENTER to finish)",
    ]
    accepted = False
    while True:
        disp = frame.copy()
        # Echo the clicks back so the user can see what they marked.
        for i, (px, py) in enumerate(clicks):
            col = (0, 200, 255) if i < 2 else (90, 220, 120)
            cv2.circle(disp, (int(px), int(py)), 5, col, -1, cv2.LINE_AA)
            cv2.putText(disp, str(i + 1), (int(px) + 8, int(py) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        if len(clicks) >= 2:
            p0 = (int(clicks[0][0]), int(clicks[0][1]))
            p1 = (int(clicks[1][0]), int(clicks[1][1]))
            cv2.line(disp, p0, p1, (0, 200, 255), 2, cv2.LINE_AA)
        if len(clicks) >= 4:
            tl = (int(clicks[2][0]), int(clicks[2][1]))
            br = (int(clicks[3][0]), int(clicks[3][1]))
            cv2.rectangle(disp, tl, br, (90, 220, 120), 2)

        msg = prompts[min(len(clicks), 3)] if len(clicks) < 4 else "ENTER to accept"
        cv2.putText(disp, msg, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (60, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, disp)

        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):          # ENTER / SPACE
            if len(clicks) >= 2:
                accepted = True
                break
        elif key == ord("r"):
            clicks.clear()
        elif key in (27, ord("q")):  # ESC / q
            break

    cv2.destroyWindow(win)
    if not accepted or len(clicks) < 2:
        raise RuntimeError("Calibration cancelled before both rim edges were set.")

    (lx, ly), (rx, ry) = clicks[0], clicks[1]
    width = abs(rx - lx)
    if width <= 0:
        raise RuntimeError("Rim edges coincide; width is zero. Re-run calibration.")
    cx = (lx + rx) / 2.0
    cy = (ly + ry) / 2.0

    backboard = None
    if len(clicks) >= 4:
        (x2, y2), (x3, y3) = clicks[2], clicks[3]
        bx, by = min(x2, x3), min(y2, y3)
        bw, bh = abs(x3 - x2), abs(y3 - y2)
        if bw > 0 and bh > 0:
            backboard = (float(bx), float(by), float(bw), float(bh))

    return T.RimModel(
        cx=float(cx), cy=float(cy), width=float(width),
        backboard=backboard,
        px_per_ft=float(width) / C.RIM_DIAMETER_FT,
        camera_view="front",
        source="manual",
    )
