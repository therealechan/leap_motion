#!/usr/bin/env python3
"""
Lip Motion Tracker — a live demo that uses the MacBook camera to track lip motion.

Uses MediaPipe FaceLandmarker (Tasks API) to extract the 478-point face mesh plus
ARKit-style blendshapes. From those we draw the lips in real time and read out
mouth metrics: openness (jawOpen), smile, pucker ("kiss") and funnel ("ooh"),
plus a geometric Mouth Aspect Ratio (MAR) and a coarse viseme guess.

Controls (while the window is focused):
    q / ESC  quit
    m        toggle the full lip mesh dots
    h        toggle the HUD panel
    space    freeze / unfreeze the frame

Run:
    python3 lip_tracker.py                 # default camera (index 0)
    python3 lip_tracker.py --camera 1      # pick a different camera
    python3 lip_tracker.py --no-mirror     # disable the selfie mirror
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

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# --- Lip landmark index loops (MediaPipe canonical face mesh) ---------------
# Outer lip contour, as a single closed loop.
OUTER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
             291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
# Inner lip contour (the mouth opening), as a single closed loop.
INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
             308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

LIP_CORNER_L = 61    # left mouth corner
LIP_CORNER_R = 291   # right mouth corner
UPPER_INNER = 13     # center of upper lip (inner)
LOWER_INNER = 14     # center of lower lip (inner)

# Vertical inner-lip pairs sampled across the mouth, for a robust MAR.
MAR_PAIRS = [(82, 87), (13, 14), (312, 317)]

# All unique lip indices, for the mesh-dot overlay.
ALL_LIP = sorted(set(OUTER_LIP + INNER_LIP +
                     [a for a, _ in MAR_PAIRS] + [b for _, b in MAR_PAIRS]))


def lerp_color(c0, c1, t):
    """Linear interpolate between two BGR colors. t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return tuple(int(round(c0[i] + (c1[i] - c0[i]) * t)) for i in range(3))


def to_pixels(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def blendshape_dict(blendshapes):
    """Turn a list of mediapipe Category into {name: score}."""
    return {c.category_name: c.score for c in blendshapes}


def classify_gesture(bs, mar):
    """Map blendshape scores to a coarse, human-readable lip gesture."""
    jaw = bs.get("jawOpen", 0.0)
    pucker = bs.get("mouthPucker", 0.0)
    funnel = bs.get("mouthFunnel", 0.0)
    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
    frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))

    if jaw > 0.55:
        return "MOUTH WIDE OPEN", (60, 60, 235)
    if pucker > 0.55 and jaw < 0.25:
        return "KISS / PUCKER", (200, 120, 255)
    if funnel > 0.45:
        return 'OOH (funnel)', (235, 180, 60)
    if smile > 0.45:
        return "SMILE", (90, 220, 90)
    if frown > 0.45:
        return "FROWN", (120, 120, 235)
    if jaw > 0.3:
        return "MOUTH OPEN", (90, 200, 235)
    return "NEUTRAL", (200, 200, 200)


def guess_viseme(bs, mar):
    """A crude vowel-shape (viseme) guess from blendshapes — just for fun."""
    jaw = bs.get("jawOpen", 0.0)
    pucker = bs.get("mouthPucker", 0.0)
    funnel = bs.get("mouthFunnel", 0.0)
    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
    if jaw < 0.12 and pucker < 0.2:
        return "(closed)"
    if pucker > 0.45 or funnel > 0.45:
        return "OO / W"
    if jaw > 0.45:
        return "AH"
    if smile > 0.4:
        return "EE"
    if jaw > 0.2:
        return "EH"
    return "M / B / P"


def draw_bar(img, x, y, w, h, value, label, color):
    """Draw a labeled horizontal meter. value in [0, 1]."""
    value = max(0.0, min(1.0, value))
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)
    cv2.putText(img, f"{label}", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(img, f"{value:0.2f}", (x + w + 8, y + h - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_lips(frame, landmarks, w, h, show_mesh):
    """Draw the lip contours and a translucent fill colored by openness."""
    outer = np.array([to_pixels(landmarks, i, w, h) for i in OUTER_LIP], np.int32)
    inner = np.array([to_pixels(landmarks, i, w, h) for i in INNER_LIP], np.int32)

    # MAR: average vertical inner-lip gap / mouth width.
    width = np.linalg.norm(to_pixels(landmarks, LIP_CORNER_R, w, h) -
                           to_pixels(landmarks, LIP_CORNER_L, w, h)) + 1e-6
    verticals = [np.linalg.norm(to_pixels(landmarks, a, w, h) -
                                to_pixels(landmarks, b, w, h)) for a, b in MAR_PAIRS]
    mar = float(np.mean(verticals) / width)

    # Color the mouth opening from calm cyan -> hot red as it opens.
    open_t = min(1.0, mar / 0.6)
    fill_color = lerp_color((180, 200, 80), (60, 60, 235), open_t)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [inner], fill_color)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    cv2.polylines(frame, [outer], True, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.polylines(frame, [inner], True, (90, 230, 255), 2, cv2.LINE_AA)

    if show_mesh:
        for i in ALL_LIP:
            p = to_pixels(landmarks, i, w, h).astype(int)
            cv2.circle(frame, tuple(p), 1, (0, 255, 0), -1, cv2.LINE_AA)

    # Highlight the corners and the vertical-opening line.
    for idx in (LIP_CORNER_L, LIP_CORNER_R):
        p = to_pixels(landmarks, idx, w, h).astype(int)
        cv2.circle(frame, tuple(p), 4, (0, 165, 255), -1, cv2.LINE_AA)
    up = to_pixels(landmarks, UPPER_INNER, w, h).astype(int)
    lo = to_pixels(landmarks, LOWER_INNER, w, h).astype(int)
    cv2.line(frame, tuple(up), tuple(lo), (0, 255, 255), 1, cv2.LINE_AA)

    return mar, width


def draw_hud(frame, bs, mar, gesture, gcolor, viseme, fps):
    h, w = frame.shape[:2]
    panel_w, panel_h = 270, 250
    x0, y0 = 10, 10
    panel = frame[y0:y0 + panel_h, x0:x0 + panel_w].copy()
    dark = np.zeros_like(panel)
    cv2.addWeighted(dark, 0.55, panel, 0.45, 0, panel)
    frame[y0:y0 + panel_h, x0:x0 + panel_w] = panel
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (120, 120, 120), 1)

    cv2.putText(frame, "LIP MOTION TRACKER", (x0 + 12, y0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
    bx, bw, bh = x0 + 14, 150, 12
    items = [
        ("Open (jaw)", bs.get("jawOpen", 0.0), (90, 200, 235)),
        ("Smile", smile, (90, 220, 90)),
        ("Pucker", bs.get("mouthPucker", 0.0), (200, 120, 255)),
        ("Funnel", bs.get("mouthFunnel", 0.0), (235, 180, 60)),
        ("MAR", min(1.0, mar / 0.8), (90, 230, 255)),
    ]
    y = y0 + 56
    for label, val, color in items:
        draw_bar(frame, bx, y, bw, bh, val, label, color)
        y += 34

    cv2.putText(frame, f"{gesture}", (x0 + 12, y0 + panel_h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, gcolor, 2, cv2.LINE_AA)
    cv2.putText(frame, f"viseme: {viseme}", (x0 + 12, y0 + panel_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 110, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)


def build_landmarker():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Model not found: {MODEL_PATH}\n"
                 "Download it with the command in README.md first.")
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


def open_camera(index):
    # AVFoundation is the native macOS backend.
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    ap = argparse.ArgumentParser(description="MacBook camera lip motion tracker")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--no-mirror", action="store_true", help="disable selfie mirror")
    args = ap.parse_args()

    landmarker = build_landmarker()
    cap = open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. "
                 "Grant camera access to your terminal in System Settings > "
                 "Privacy & Security > Camera.")

    win = "Lip Motion Tracker  (q=quit  m=mesh  h=hud  space=freeze)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    show_mesh = False
    show_hud = True
    frozen = False
    last_frame = None
    fps_hist = collections.deque(maxlen=30)
    t_prev = time.time()
    start = time.time()

    while True:
        if not frozen:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from camera.", file=sys.stderr)
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            last_frame = frame
        else:
            frame = last_frame.copy()

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.time() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, ts_ms)

        now = time.time()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = float(np.mean(fps_hist)) if fps_hist else 0.0

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            mar, _ = draw_lips(frame, landmarks, w, h, show_mesh)
            bs = blendshape_dict(result.face_blendshapes[0]) if result.face_blendshapes else {}
            gesture, gcolor = classify_gesture(bs, mar)
            viseme = guess_viseme(bs, mar)
            if show_hud:
                draw_hud(frame, bs, mar, gesture, gcolor, viseme, fps)
        else:
            cv2.putText(frame, "No face detected", (30, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            if show_hud:
                cv2.putText(frame, f"{fps:4.1f} FPS", (w - 110, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            show_mesh = not show_mesh
        elif key == ord("h"):
            show_hud = not show_hud
        elif key == ord(" "):
            frozen = not frozen

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
