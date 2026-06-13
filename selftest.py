#!/usr/bin/env python3
"""
Headless self-test for the lip tracker.

Grabs a few frames from the MacBook camera, runs FaceLandmarker, prints the lip
metrics, and writes an annotated snapshot to `selftest_snapshot.jpg` so the
pipeline can be verified without opening an interactive window.

Usage: python3 selftest.py [--camera 0] [--frames 30]
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp

import lip_tracker as lt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()

    print(f"OpenCV {cv2.__version__} | MediaPipe {mp.__version__} | NumPy {np.__version__}")
    print(f"Model: {lt.MODEL_PATH} ({'found' if os.path.exists(lt.MODEL_PATH) else 'MISSING'})")

    landmarker = lt.build_landmarker()
    cap = lt.open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"FAIL: could not open camera {args.camera}. "
                 "Grant camera access in System Settings > Privacy & Security > Camera.")

    start = time.time()
    detected = 0
    last_annotated = None
    last_metrics = None

    for i in range(args.frames):
        ok, frame = cap.read()
        if not ok:
            print(f"  frame {i}: read failed")
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.time() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, ts_ms)

        if result.face_landmarks:
            detected += 1
            landmarks = result.face_landmarks[0]
            mar, width = lt.draw_lips(frame, landmarks, w, h, show_mesh=True)
            bs = lt.blendshape_dict(result.face_blendshapes[0]) if result.face_blendshapes else {}
            gesture, gcolor = lt.classify_gesture(bs, mar)
            viseme = lt.guess_viseme(bs, mar)
            lt.draw_hud(frame, bs, mar, gesture, gcolor, viseme, 0.0)
            last_annotated = frame.copy()
            last_metrics = (mar, width, bs, gesture, viseme)

    cap.release()

    print(f"\nFrames processed: {args.frames} | frames with a face: {detected}")
    if last_metrics:
        mar, width, bs, gesture, viseme = last_metrics
        print(f"Last frame metrics:")
        print(f"  MAR (mouth aspect ratio): {mar:0.3f}")
        print(f"  mouth width (px):         {width:0.1f}")
        print(f"  jawOpen:   {bs.get('jawOpen', 0):0.3f}")
        print(f"  smile:     {0.5*(bs.get('mouthSmileLeft',0)+bs.get('mouthSmileRight',0)):0.3f}")
        print(f"  pucker:    {bs.get('mouthPucker', 0):0.3f}")
        print(f"  funnel:    {bs.get('mouthFunnel', 0):0.3f}")
        print(f"  gesture:   {gesture}")
        print(f"  viseme:    {viseme}")

    if last_annotated is not None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest_snapshot.jpg")
        cv2.imwrite(out, last_annotated)
        print(f"\nAnnotated snapshot saved: {out}")
        print("PASS: camera + face mesh + lip tracking pipeline works.")
    else:
        print("\nWARN: pipeline ran but no face was detected in any frame.")
        print("      Make sure your face is lit and visible to the camera.")


if __name__ == "__main__":
    main()
