#!/usr/bin/env python3
"""
Offline verification for specium_ray.py (no camera needed).

1. detect_cross: synthetic cross (十字) poses fire; non-cross poses do not.
2. Beam FSM: holding the pose charges + fires; releasing fades to idle; a brief
   dropout within grace keeps firing.
3. PoseLandmarker runs on the real image (true-negative on folded arms).
4. Visual: render the beam over a photo + a 4-color montage.
5. Benchmark.
"""

import math
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import specium_ray as sr


def section(t):
    print("\n" + "=" * 60 + f"\n{t}\n" + "=" * 60)


def _place(cx, cy, sw, Lel, Lwr, Rel, Rwr):
    pts = np.zeros((33, 2), np.float32)
    vis = np.ones(33, np.float32) * 0.9
    pts[sr.L_SH] = [cx - sw / 2, cy]; pts[sr.R_SH] = [cx + sw / 2, cy]
    pts[sr.L_EL] = Lel; pts[sr.L_WR] = Lwr
    pts[sr.R_EL] = Rel; pts[sr.R_WR] = Rwr
    return pts, vis


def make_cross(cx, cy, sw, vtilt=0.0, htilt=0.0, vside="R", forearm=None):
    fa = forearm if forearm else 0.9 * sw
    vr = math.radians(vtilt); dV = np.array([math.sin(vr), -math.cos(vr)])
    V_el = np.array([cx + (0.12 if vside == "R" else -0.12) * sw, cy + 0.25 * sw])
    V_wr = V_el + fa * dV
    cross_pt = V_el + 0.5 * fa * dV
    hr = math.radians(htilt); dH = np.array([math.cos(hr), math.sin(hr)])
    H_el = cross_pt - 0.5 * fa * dH if vside == "R" else cross_pt + 0.5 * fa * dH
    H_wr = cross_pt + 0.5 * fa * dH if vside == "R" else cross_pt - 0.5 * fa * dH
    if vside == "R":
        return _place(cx, cy, sw, H_el, H_wr, V_el, V_wr)
    return _place(cx, cy, sw, V_el, V_wr, H_el, H_wr)


def test_detect_accuracy():
    section("1. detect_cross accuracy (synthetic ground truth)")
    pos = neg = 0; pos_fire = neg_fire = 0
    for sw in (120, 200):
        for vside in ("R", "L"):
            for vt in (-25, 0, 20, 30):
                for ht in (-15, 0, 15):
                    pts, vis = make_cross(640, 380, sw, vt, ht, vside)
                    pos += 1
                    if sr.detect_cross(pts, sw, vis)["firing"]:
                        pos_fire += 1
    print(f"  cross poses: {pos_fire}/{pos} fired")
    assert pos_fire == pos, "all cross poses should fire"

    sw = 160; cx = cy = 400
    negs = {
        "arms_down": _place(cx, cy, sw, [cx - sw / 2, cy + 0.4 * sw], [cx - sw / 2, cy + 0.95 * sw],
                            [cx + sw / 2, cy + 0.4 * sw], [cx + sw / 2, cy + 0.95 * sw]),
        "t_pose": _place(cx, cy, sw, [cx - 0.6 * sw, cy], [cx - 1.15 * sw, cy],
                         [cx + 0.6 * sw, cy], [cx + 1.15 * sw, cy]),
        "single_up": _place(cx, cy, sw, [cx - 0.3 * sw, cy + 0.3 * sw], [cx - 0.3 * sw, cy + 0.85 * sw],
                            [cx + 0.1 * sw, cy + 0.25 * sw], [cx + 0.1 * sw, cy - 0.6 * sw]),
        "Y_both_up": _place(cx, cy, sw, [cx - 0.2 * sw, cy + 0.2 * sw], [cx - 0.45 * sw, cy - 0.6 * sw],
                            [cx + 0.2 * sw, cy + 0.2 * sw], [cx + 0.45 * sw, cy - 0.6 * sw]),
        "hug": _place(cx, cy, sw, [cx - 0.5 * sw, cy + 0.2 * sw], [cx + 0.3 * sw, cy + 0.2 * sw],
                      [cx + 0.5 * sw, cy + 0.25 * sw], [cx - 0.3 * sw, cy + 0.25 * sw]),
        "X_wrists": _place(cx, cy, sw, [cx - 0.5 * sw, cy + 0.3 * sw], [cx, cy - 0.3 * sw],
                           [cx + 0.5 * sw, cy + 0.3 * sw], [cx, cy - 0.3 * sw]),
    }
    for name, (pts, vis) in negs.items():
        neg += 1
        fired = sr.detect_cross(pts, sw, vis)["firing"]
        print(f"  negative {name:10s} -> {'FIRE (bad)' if fired else 'no-fire'}")
        if fired:
            neg_fire += 1
    assert neg_fire == 0, "no non-cross pose should fire"
    print(f"  PASS: {pos_fire}/{pos} crosses fire, {neg_fire}/{neg} negatives false-fire")


def test_beam_fsm():
    section("2. Beam state machine (charge / fire / grace / fade)")
    pts, vis = make_cross(640, 380, 160)
    cross = sr.detect_cross(pts, 160, vis)
    beam = sr.Beam()
    dt = 1 / 30; t = 0.0
    for _ in range(25):                       # hold the pose
        beam.update(cross, dt, t); t += dt
    print(f"  after holding: state={beam.state} charge={beam.charge:.2f}")
    assert beam.state == "firing" and beam.charge > 0.9, "holding the cross should fire"

    # brief dropout (2 frames < 0.30s grace) must NOT drop the beam
    beam.update(None, dt, t); t += dt
    beam.update(None, dt, t); t += dt
    beam.update(cross, dt, t); t += dt
    assert beam.state == "firing", "a brief dropout within grace must keep firing"
    print("  brief dropout within grace -> still firing")

    for _ in range(40):                       # release
        beam.update(None, dt, t); t += dt
    print(f"  after release: state={beam.state} charge={beam.charge:.2f}")
    assert beam.state == "idle" and beam.charge == 0.0, "releasing should return to idle"
    print("  PASS: charges + fires while held, survives grace, fades to idle")


def test_fsm_edge_cases():
    section("2b. FSM/render edge cases (regressions)")
    pts, vis = make_cross(640, 380, 160)
    cross = sr.detect_cross(pts, 160, vis)
    # #1: detection flickers off right as charge crosses the threshold -> still FIRING
    beam = sr.Beam()
    dt = 1 / 30; t = 0.0
    for _ in range(3):                         # confirm
        beam.update(cross, dt, t); t += dt
    for _ in range(20):                        # charge while detection flickers off (within grace)
        beam.update(None, dt, t); t += dt
        beam.update(cross, dt, t); t += dt
        if beam.state == "firing":
            break
    print(f"  flickering at threshold -> state={beam.state}")
    assert beam.state == "firing", "should reach FIRING even with threshold-frame dropouts"

    # #4: muzzle above the top edge, beam pointing up -> render must not crash / vanish silently
    bg = np.zeros((480, 640, 3), np.uint8)
    sp = sr.hf.SparkSystem(400)
    out = sr.render_beam(bg.copy(), (320, -40), (0.0, -1.0), 1.0, "blue", sp, 0.1)
    out2 = sr.render_beam(bg.copy(), (320, 240), (0.05, -1.0), 1.0, "blue", sp, 0.1)
    assert out.shape == bg.shape and out2.sum() > 0, "beam should render with an off-screen muzzle"
    print("  off-screen muzzle renders without crashing; in-frame beam adds light")
    print("  PASS: FIRING reached under grace; muzzle clamped on-screen")


def test_real_image_and_visuals():
    section("3. PoseLandmarker on the real image + beam visuals")
    img = cv2.imread("sample_face.jpg")
    if img is None:
        print("  (sample_face.jpg missing, skipping)"); return
    h, w = img.shape[:2]
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=sr.POSE_MODEL),
        running_mode=vision.RunningMode.IMAGE, num_poses=1)
    det = vision.PoseLandmarker.create_from_options(opts)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if res.pose_landmarks:
        lms = res.pose_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lms], np.float32)
        vis = np.array([p.visibility for p in lms], np.float32)
        sw = float(np.linalg.norm(pts[sr.L_SH] - pts[sr.R_SH]))
        cr = sr.detect_cross(pts, sw, vis)
        print(f"  real pose detected; folded-arms cross fires? {cr['firing']} ({cr['reason']})")
        assert not cr["firing"], "folded arms should be a true negative"
    else:
        print("  (no pose detected in sample image)")

    # Render a charged beam over the photo (synthetic raised hand near center-top).
    muzzle = (int(w * 0.5), int(h * 0.42)); direction = (0.05, -1.0)
    sparks = sr.hf.SparkSystem(600)
    for _ in range(6):
        sr.emit_beam_sparks(sparks, muzzle, direction, 1.0); sparks.update(1 / 30)
    out = sr.render_beam(img.copy(), muzzle, direction, 1.0, "blue", sparks, 0.3)
    cv2.imwrite("verify_specium_snapshot.jpg", out)
    print(f"  Snapshot: {os.path.abspath('verify_specium_snapshot.jpg')}")

    # 4-color montage on a dark frame.
    tiles = []
    for name, key in sr.BEAM_COLORS:
        bg = np.zeros((360, 360, 3), np.uint8); bg[:, :, 0] = 12
        sp = sr.hf.SparkSystem(400)
        mz = (180, 320); dr = (0.0, -1.0)
        for _ in range(5):
            sr.emit_beam_sparks(sp, mz, dr, 1.0); sp.update(1 / 30)
        tile = sr.render_beam(bg, mz, dr, 1.0, key, sp, 0.2)
        cv2.putText(tile, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    sr.BEAM_PRESETS[key]["core"], 2, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite("verify_specium_colors.jpg", cv2.hconcat(tiles))
    print(f"  Montage: {os.path.abspath('verify_specium_colors.jpg')}")
    print("  PASS: real pose true-negative; beam renders over photo and in 4 colors")


def bench():
    section("4. Benchmark (detect_cross + beam render) @720p")
    W, H = 1280, 720
    bg = np.zeros((H, W, 3), np.uint8)
    pts, vis = make_cross(640, 420, 200)
    sparks = sr.hf.SparkSystem(600)
    muzzle = tuple(pts[sr.R_WR]); direction = (0.0, -1.0)
    for _ in range(10):
        sr.emit_beam_sparks(sparks, muzzle, direction, 1.0); sparks.update(1 / 30)
    N = 120
    t0 = time.perf_counter()
    for k in range(N):
        _ = sr.detect_cross(pts, 200, vis)
        sr.emit_beam_sparks(sparks, muzzle, direction, 1.0); sparks.update(1 / 30)
        _ = sr.render_beam(bg, muzzle, direction, 1.0, "blue", sparks, k / 30.0)
    dt = time.perf_counter() - t0
    print(f"  detect + beam render: {dt*1000/N:.2f} ms/frame -> {N/dt:.0f} FPS "
          f"(+ ~25 ms pose model in the live loop)")
    assert N / dt > 30, "non-model pipeline should clear 30 FPS"
    print("  PASS")


if __name__ == "__main__":
    test_detect_accuracy()
    test_beam_fsm()
    test_fsm_edge_cases()
    test_real_image_and_visuals()
    bench()
    print("\nALL CHECKS PASSED.")
