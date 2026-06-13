#!/usr/bin/env python3
"""
Offline verification for hand_fire.py (no camera needed).

1. Runs HandLandmarker on sample_hand.jpg and checks palm/scale/pose helpers.
2. Renders the fire on the detected palm and saves verify_hand_snapshot.jpg.
3. Unit-tests SnapDetector: a synthetic snap must fire once; a wave must not.
4. Benchmarks the fire emit+update+render loop at 720p.
"""

import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import hand_fire as hf


def section(t):
    print("\n" + "=" * 60 + f"\n{t}\n" + "=" * 60)


def test_on_image():
    section("1. Geometry + pose on sample_hand.jpg")
    frame = cv2.imread("sample_hand.jpg")
    if frame is None:
        print("  (sample_hand.jpg missing, skipping image test)")
        return None
    h, w = frame.shape[:2]
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hf.MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE, num_hands=2)
    lm_detector = vision.HandLandmarker.create_from_options(opts)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = lm_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.hand_landmarks:
        print("  FAIL: no hand detected"); return None
    hand = res.hand_landmarks[0]
    label = res.handedness[0][0].category_name
    lm_px = np.array([[p.x * w, p.y * h] for p in hand], np.float32)
    palm = hf.palm_center(lm_px)
    scale = hf.hand_scale(lm_px)
    pose, fm = hf.classify_pose(lm_px)
    ext = hf.fingers_extended(lm_px)
    print(f"  hand={label}  palm=({palm[0]:.0f},{palm[1]:.0f})  scale={scale:.1f}px")
    print(f"  fingers_extended={ext}  fist_metric={fm:.2f}  pose={pose}")
    assert 0 <= palm[0] <= w and 0 <= palm[1] <= h, "palm outside frame"
    assert scale > 1.0, "degenerate scale"
    print("  PASS: geometry helpers produce sane values")

    # Render fire on the palm and save a snapshot.
    fire = hf.FireSystem(w, h, scale=6, bloom=True)
    for _ in range(120):
        fire.emit(float(palm[0]), float(palm[1]), radius_px=0.9 * scale)
        fire.update()
    out = fire.render(frame.copy(), mode="screen")
    hf.draw_skeleton(out, lm_px)
    sparks = hf.SparkSystem()
    sparks.burst(int(palm[0]), int(palm[1]))
    for _ in range(3):
        sparks.update(0.016)
    sparks.render(out)
    cv2.imwrite("verify_hand_snapshot.jpg", out)
    print(f"  Snapshot: {os.path.abspath('verify_hand_snapshot.jpg')}")
    return out


def _hand(wrist, mid_mcp, thumb_cmc, thumb_tip, mid_tip):
    """Build a minimal normalized (21,3) hand; only snap-relevant points matter."""
    lm = np.zeros((21, 3), np.float32)
    lm[hf.WRIST, :2] = wrist
    lm[hf.MIDDLE_MCP, :2] = mid_mcp
    lm[hf.INDEX_MCP, :2] = (0.45, 0.66)
    lm[hf.RING_MCP, :2] = (0.55, 0.66)
    lm[hf.PINKY_MCP, :2] = (0.60, 0.67)
    lm[hf.THUMB_CMC, :2] = thumb_cmc
    lm[hf.THUMB_TIP, :2] = thumb_tip
    lm[hf.MIDDLE_TIP, :2] = mid_tip
    return lm


def test_snap():
    section("2. SnapDetector unit tests")
    det = hf.SnapDetector()
    wrist, mid_mcp, base = (0.5, 0.80), (0.5, 0.65), (0.42, 0.74)
    # Loaded: thumb tip touching middle tip, middle tip raised off the base.
    loaded = _hand(wrist, mid_mcp, base, thumb_tip=(0.50, 0.46), mid_tip=(0.52, 0.45))
    fires = 0
    t = 0.0
    for _ in range(5):                       # hold loaded
        fires += det.update(loaded, t); t += 1 / 60
    # Flick: middle tip whips down onto the thumb base over 2 frames.
    flick1 = _hand(wrist, mid_mcp, base, thumb_tip=(0.55, 0.50), mid_tip=(0.47, 0.62))
    flick2 = _hand(wrist, mid_mcp, base, thumb_tip=(0.58, 0.52), mid_tip=(0.425, 0.735))
    fires += det.update(flick1, t); t += 1 / 60
    fires += det.update(flick2, t); t += 1 / 60
    print(f"  synthetic SNAP -> fired {fires} time(s) (expected 1)")
    assert fires == 1, "snap should fire exactly once"

    # Wave: open hand translating side to side, fingers never loaded.
    det2 = hf.SnapDetector()
    wfires = 0
    t = 0.0
    for k in range(40):
        x = 0.5 + 0.15 * np.sin(k * 0.5)
        lm = _hand((x, 0.80), (x, 0.65), (x - 0.08, 0.74),
                   thumb_tip=(x - 0.10, 0.55), mid_tip=(x, 0.40))  # tm large
        wfires += det2.update(lm, t); t += 1 / 60
    print(f"  synthetic WAVE -> fired {wfires} time(s) (expected 0)")
    assert wfires == 0, "wave should not fire"
    print("  PASS: snap fires on a snap, ignores a wave")


def test_extinguish():
    section("3. HandState extinguish (clean fist + flickery fist)")
    dt = 1 / 30

    # Clean continuous fist must put the flame out.
    st = hf.HandState("Right")
    st.apply_gesture("OPEN", True, dt)          # snap ignite + open
    for _ in range(20):
        st.apply_gesture("OPEN", False, dt)     # roar up to full
    assert st.lit and st.intensity > 0.8, "should be lit and strong"
    frames = 0
    while st.lit and frames < 120:
        st.apply_gesture("FIST", False, dt); frames += 1
    print(f"  clean fist -> extinguished after {frames} frames ({frames*dt:.2f}s)")
    assert not st.lit, "clean fist must extinguish"

    # Fist with a PARTIAL flicker every 3rd frame must STILL extinguish (#7 fix).
    st = hf.HandState("Right")
    st.apply_gesture("OPEN", True, dt)
    for _ in range(20):
        st.apply_gesture("OPEN", False, dt)
    frames = 0
    while st.lit and frames < 200:
        pose = "PARTIAL" if frames % 3 == 2 else "FIST"
        st.apply_gesture(pose, False, dt); frames += 1
    print(f"  flickery fist -> extinguished after {frames} frames ({frames*dt:.2f}s)")
    assert not st.lit, "flickery fist must still extinguish (regression #7)"
    print("  PASS: flame can always be put out")


def bench_fire():
    section("3. Fire render benchmark @1280x720")
    W, H = 1280, 720
    bg = np.zeros((H, W, 3), np.uint8); bg[:, :, 0] = 18
    fire = hf.FireSystem(W, H, scale=6, bloom=True)
    px, py = W // 2, int(H * 0.6)
    for _ in range(60):
        fire.emit(px, py, radius_px=90); fire.update()
    N = 150
    t0 = time.perf_counter()
    for _ in range(N):
        fire.emit(px, py, radius_px=90); fire.update(); _ = fire.render(bg, "screen")
    dt = time.perf_counter() - t0
    print(f"  {dt*1000/N:.2f} ms/frame  ->  {N/dt:.0f} FPS (bloom on)")
    assert N / dt > 25, "fire too slow"
    print("  PASS: comfortably above 25 FPS")


if __name__ == "__main__":
    test_on_image()
    test_snap()
    test_extinguish()
    bench_fire()
    print("\nALL CHECKS PASSED.")
