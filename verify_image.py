#!/usr/bin/env python3
"""
Offline pipeline verification (no camera needed).

Runs the exact lip-tracking detection + drawing + metrics + HUD on a static
image, so the full pipeline can be proven independently of camera permission.

Usage: python3 verify_image.py [image.jpg]
"""

import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import lip_tracker as lt


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "sample_face.jpg"
    if not os.path.exists(img_path):
        sys.exit(f"Image not found: {img_path}")

    frame = cv2.imread(img_path)
    if frame is None:
        sys.exit(f"Could not read image: {img_path}")
    h, w = frame.shape[:2]

    base_options = mp_python.BaseOptions(model_asset_path=lt.MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        sys.exit("FAIL: no face detected in the image.")

    landmarks = result.face_landmarks[0]
    print(f"Detected face with {len(landmarks)} landmarks "
          f"({len(lt.ALL_LIP)} of them are lip points used here).")

    mar, width = lt.draw_lips(frame, landmarks, w, h, show_mesh=True)
    bs = lt.blendshape_dict(result.face_blendshapes[0]) if result.face_blendshapes else {}
    gesture, gcolor = lt.classify_gesture(bs, mar)
    viseme = lt.guess_viseme(bs, mar)
    lt.draw_hud(frame, bs, mar, gesture, gcolor, viseme, 0.0)

    print(f"  MAR:     {mar:0.3f}")
    print(f"  width:   {width:0.1f} px")
    print(f"  jawOpen: {bs.get('jawOpen', 0):0.3f}")
    print(f"  smile:   {0.5*(bs.get('mouthSmileLeft',0)+bs.get('mouthSmileRight',0)):0.3f}")
    print(f"  pucker:  {bs.get('mouthPucker', 0):0.3f}")
    print(f"  funnel:  {bs.get('mouthFunnel', 0):0.3f}")
    print(f"  gesture: {gesture}  |  viseme: {viseme}")

    out = "verify_snapshot.jpg"
    cv2.imwrite(out, frame)
    print(f"\nAnnotated output: {os.path.abspath(out)}")
    print("PASS: detection + lip drawing + metrics + HUD all work.")


if __name__ == "__main__":
    main()
