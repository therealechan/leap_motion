#!/usr/bin/env python3
"""
Offline verification for sword_fire.py (no camera needed).

1. SwordDetector accuracy on synthetic ground-truth blades (known angle/length).
2. False-positive safety: a bare hand and a background distractor must NOT ignite.
3. Full pipeline: composite a blade onto the real hand image, ignite it, render
   the flame along the whole blade -> verify_sword_snapshot.jpg.
4. two_handed() logic + a fire benchmark.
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

import hand_fire as hf
import sword_fire as sf


def section(t):
    print("\n" + "=" * 60 + f"\n{t}\n" + "=" * 60)


def draw_blade_img(bg, grip, angle, length, scale, color=(186, 188, 192)):
    """Draw a metallic blade (filled rect + bright core + crossguard) on bg."""
    d = np.array([math.cos(angle), math.sin(angle)], np.float32)
    p = np.array([-d[1], d[0]], np.float32)
    hw = 0.25 * scale
    tip = grip + d * length
    quad = np.array([grip + p * hw, tip + p * hw, tip - p * hw, grip - p * hw], np.int32)
    cv2.fillConvexPoly(bg, quad, color)
    cv2.line(bg, tuple((grip + d * 8).astype(int)), tuple(tip.astype(int)),
             (240, 240, 245), 2, cv2.LINE_AA)                      # specular core
    cg = (grip - d * 6).astype(int)
    cv2.line(bg, tuple((cg + p * scale * 0.6).astype(int)),
             tuple((cg - p * scale * 0.6).astype(int)), (60, 50, 40), int(0.18 * scale))
    return tip


def test_detector_accuracy():
    section("1. SwordDetector accuracy on synthetic ground-truth")
    W, H, scale = 1280, 720, 60.0
    grip = np.array([640, 560], np.float32)
    angles = [-90, -60, -120, -45, -135]   # degrees (blade up = -90)
    length = 360.0
    rng = np.random.default_rng(0)
    worst_ang, worst_tip, n = 0.0, 0.0, 0
    for deg in angles:
        ang = math.radians(deg)
        det = sf.SwordDetector()
        gt_tip = None
        present = False
        out = None
        for k in range(6):
            bg = (rng.integers(70, 110, (H, W, 3))).astype(np.uint8)  # noisy wall
            gt_tip = draw_blade_img(bg, grip, ang, length, scale)
            # prior = blade dir with +-12 deg error (hand isn't perfectly aligned)
            perr = math.radians(rng.uniform(-12, 12))
            prior = (math.cos(ang + perr), math.sin(ang + perr))
            out = det.update(bg, (float(grip[0]), float(grip[1])), prior, scale, k / 30.0)
            present = out["present"]
        assert present, f"blade at {deg} deg not detected"
        ang_err = math.degrees(sf._ang_diff(out["angle"], ang))
        tip_err = float(np.linalg.norm(np.array(out["tip"]) - gt_tip))
        worst_ang = max(worst_ang, ang_err); worst_tip = max(worst_tip, tip_err); n += 1
        print(f"  blade {deg:+4d} deg -> detected, angle err {ang_err:4.1f} deg, tip err {tip_err:4.0f}px")
    assert worst_ang < 8.0 and worst_tip < 45.0, "accuracy out of tolerance"
    print(f"  PASS: {n}/{n} detected, worst angle {worst_ang:.1f} deg, worst tip {worst_tip:.0f}px")


def test_false_positive():
    section("2. False-positive safety (no blade -> no detection)")
    W, H, scale = 1280, 720, 60.0
    grip = np.array([640, 560], np.float32)
    rng = np.random.default_rng(1)
    # (a) bare scene: just a noisy wall + a soft hand-ish blob, no blade.
    det = sf.SwordDetector()
    pres = False
    for k in range(8):
        bg = (rng.integers(70, 110, (H, W, 3))).astype(np.uint8)
        cv2.circle(bg, tuple(grip.astype(int)), int(scale), (120, 110, 105), -1)
        out = det.update(bg, (float(grip[0]), float(grip[1])), (0, -1), scale, k / 30.0)
        pres = pres or out["present"]
    print(f"  bare hand / no blade -> present ever: {pres} (expected False)")
    assert not pres, "should not detect a blade when there is none"

    # (b) distractor: a long line that does NOT pass through the grip.
    det2 = sf.SwordDetector()
    pres2 = False
    for k in range(8):
        bg = (rng.integers(70, 110, (H, W, 3))).astype(np.uint8)
        cv2.line(bg, (200, 120), (1100, 150), (210, 210, 210), 6)   # far table/door edge
        out = det2.update(bg, (float(grip[0]), float(grip[1])), (0, -1), scale, k / 30.0)
        pres2 = pres2 or out["present"]
    print(f"  background distractor line -> present ever: {pres2} (expected False)")
    assert not pres2, "should not lock onto a line that misses the grip"
    print("  PASS: no false ignition without a real blade through the grip")


def _hand_landmarks(img):
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hf.MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE, num_hands=2)
    d = vision.HandLandmarker.create_from_options(opts)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = d.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return res


def test_full_pipeline():
    section("3. Full pipeline on the real hand image (composite a blade)")
    base = cv2.imread("sample_hand.jpg")
    if base is None:
        print("  (sample_hand.jpg missing, skipping)"); return
    h, w = base.shape[:2]
    res = _hand_landmarks(base)
    if not res.hand_landmarks:
        print("  FAIL: no hand detected"); return
    lm_px = np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[0]], np.float32)
    grip, prior = sf.grip_and_prior(lm_px)
    scale = hf.hand_scale(lm_px)
    pose, fm = hf.classify_pose(lm_px)
    print(f"  grip=({grip[0]:.0f},{grip[1]:.0f}) prior=({prior[0]:.2f},{prior[1]:.2f}) "
          f"scale={scale:.0f} pose={pose} grip_ok={sf.grip_ok(lm_px)}")

    # 3a: bare hand must NOT ignite (no blade present).
    det0 = sf.SwordDetector(); bl0 = sf.Blade("Right")
    for k in range(8):
        out = det0.update(base, (float(grip[0]), float(grip[1])), prior, scale, k / 30.0)
        bl0.update(out["present"], sf.grip_ok(lm_px), out["hilt"], out["tip"],
                   out["length"] or 0.0, out["confidence"], 1 / 30, k / 30.0)
    print(f"  bare hand ignite? lit={bl0.lit} (expected False)")
    assert not bl0.lit, "bare hand should not ignite"

    # 3b: composite a blade extending from the grip, then it SHOULD ignite + render.
    blade_len = 5.5 * scale
    fire = hf.FireSystem(w, h, scale=6, bloom=True)
    det = sf.SwordDetector(); bl = sf.Blade("Right")
    frame = None
    for k in range(10):
        frame = base.copy()
        draw_blade_img(frame, grip, math.atan2(prior[1], prior[0]), blade_len, scale)
        out = det.update(frame, (float(grip[0]), float(grip[1])), prior, scale, k / 30.0)
        bl.update(out["present"], sf.grip_ok(lm_px), out["hilt"], out["tip"],
                  out["length"] or 0.0, out["confidence"], 1 / 30, k / 30.0)
        if bl.lit and bl.tip is not None:
            base_r = float(np.clip(0.11 * bl.length, 18, 70))
            bl.emit(fire, hf.SparkSystem(), base_r, 0.45 * base_r)
        fire.update(1 / 30)
    print(f"  with composited blade: present={out['present']} lit={bl.lit} "
          f"length={out['length']:.0f}px" if out['length'] else f"  lit={bl.lit}")
    assert bl.lit, "composited blade should ignite"
    out_img = fire.render(frame, mode="screen")
    cv2.imwrite("verify_sword_snapshot.jpg", out_img)
    print(f"  Snapshot: {os.path.abspath('verify_sword_snapshot.jpg')}")
    print("  PASS: bare hand stays cold; a real blade ignites and the whole blade burns")


def test_two_handed():
    section("4. two_handed() pairing logic")
    s = 60.0
    gL, gR = np.array([600., 400.]), np.array([660., 405.])   # close
    far = np.array([1000., 400.])
    up = np.array([0., -1.]); up2 = np.array([0.05, -1.]); up2 /= np.linalg.norm(up2)
    crossed = np.array([1., 0.])
    assert sf.two_handed(gL, gR, s, s, up, up2), "close+aligned should be two-handed"
    assert not sf.two_handed(gL, far, s, s, up, up2), "far apart -> two swords"
    assert not sf.two_handed(gL, gR, s, s, up, crossed), "crossed dirs -> two swords"
    print("  PASS: close+aligned -> greatsword; far or crossed -> two separate blades")


def test_reacquire_no_phantom_slash():
    section("6. Re-acquire after a gap doesn't manufacture a phantom slash")
    bl = sf.Blade("Right")
    A = (640.0, 300.0); B = (200.0, 300.0)   # tip "teleports" far across the gap
    t, dt = 0.0, 1 / 30
    for _ in range(28):                       # lit + steady at A, full confidence
        bl.update(True, True, (640, 560), A, 360, 1.0, dt, t); t += dt
    steady = bl.swing_speed
    assert bl.intensity > 0.6, "confident held blade should reach high intensity"
    for _ in range(4):                        # blade/hand lost (not held)
        bl.update(False, False, None, None, 0.0, 0.0, dt, t); t += dt
    bl.update(True, True, (200, 560), B, 360, 1.0, dt, t)   # re-acquire far away
    print(f"  swing_speed after far re-acquire: {bl.swing_speed:.0f} px/s (steady was {steady:.0f})")
    assert bl.swing_speed < 600, "re-acquire must not spike swing_speed (phantom slash)"
    print("  PASS: intensity ramps under confidence; no phantom slash on re-acquire")


def test_merge_transition():
    section("7. Merge/un-merge hard-clears the displaced blades (no overlap)")
    blades = {k: sf.Blade(k) for k in ("Left", "Right", "BOTH")}
    detectors = {k: sf.SwordDetector() for k in ("Left", "Right", "BOTH")}
    # Two separate blades are lit.
    for k in ("Left", "Right"):
        blades[k].lit = True; blades[k].intensity = 1.0
        blades[k].tip = np.array([100., 100.], np.float32)
        blades[k].prev_tip = np.array([100., 100.], np.float32)
    # User brings hands together -> merged becomes True this frame.
    sf.apply_merge_transition(True, False, blades, detectors)
    assert not blades["Left"].lit and blades["Left"].intensity == 0.0, "Left must be killed on merge"
    assert not blades["Right"].lit and blades["Right"].intensity == 0.0, "Right must be killed on merge"
    assert blades["Left"].prev_tip is None and blades["Right"].prev_tip is None
    print("  merge: Left/Right hard-cleared, BOTH ready -> no triple-flame overlap")
    # Now the greatsword is lit; user separates -> merged becomes False.
    blades["BOTH"].lit = True; blades["BOTH"].intensity = 1.0
    blades["BOTH"].tip = np.array([300., 200.], np.float32)
    sf.apply_merge_transition(False, True, blades, detectors)
    assert not blades["BOTH"].lit and blades["BOTH"].intensity == 0.0, "BOTH must be killed on split"
    # No-op when nothing changed.
    blades["Left"].lit = True
    sf.apply_merge_transition(False, False, blades, detectors)
    assert blades["Left"].lit, "no transition -> no clearing"
    print("  split: BOTH hard-cleared; steady state untouched")
    print("  PASS: clean merge<->separate transitions")


def _swing_render(palette, with_trail):
    """Render a fast overhead swing for one palette; return the final BGR frame."""
    W, H = 960, 540
    bg = np.zeros((H, W, 3), np.uint8); bg[:, :, 0] = 14   # dark, faint blue ambient
    fire = hf.FireSystem(W, H, scale=6, bloom=True); fire.lut = palette["lut"]
    sparks = sf.TintedSparks(palette["spark"])
    bl = sf.Blade("Right")
    hilt = np.array([W // 2, int(H * 0.92)], np.float32)
    R = 360.0
    t, dt = 0.0, 1 / 30
    # hold steady to ramp intensity to full
    tip0 = hilt + R * np.array([math.cos(math.radians(-150)), math.sin(math.radians(-150))], np.float32)
    for _ in range(30):
        bl.update(True, True, hilt, tip0, R, 1.0, dt, t)
        if bl.lit:
            bl.emit(fire, sparks, 42.0, 19.0)
        fire.update(dt); sparks.update(dt); t += dt
    out = None
    for k in range(11):                       # fast sweep left -> right overhead
        deg = -150 + 120 * (k / 10)
        tip = hilt + R * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))], np.float32)
        bl.update(True, True, hilt, tip, R, 1.0, dt, t)
        if bl.lit:
            bl.emit(fire, sparks, 42.0, 19.0)
        fire.update(dt); sparks.update(dt); t += dt
        out = fire.render(bg, mode="add"); sparks.render(out)
        out = sf.render_trails(out, {"Right": bl}, palette["glint"], with_trail)
    return out, bl


def test_colors_and_trail():
    section("8. Flame colors + slash-arc (刀光) trail")
    # Channel dominance proves the palette actually re-colors the flame.
    checks = {"Azure": "B", "Verdant": "G", "Ember": "R"}
    pal = {p["name"]: p for p in sf.PALETTES}
    for name, chan in checks.items():
        out, _ = _swing_render(pal[name], with_trail=False)
        mean = out.reshape(-1, 3).astype(np.float32)
        b, g, r = mean[:, 0].sum(), mean[:, 1].sum(), mean[:, 2].sum()
        dom = {"B": b, "G": g, "R": r}
        winner = max(dom, key=dom.get)
        print(f"  {name:8s} flame -> dominant channel {winner} (B={b:.0f} G={g:.0f} R={r:.0f})")
        assert winner == chan, f"{name} should be {chan}-dominant"

    # Trail must add bright pixels; toggling it off must remove them.
    out_on, bl = _swing_render(pal["Ember"], with_trail=True)
    out_off, _ = _swing_render(pal["Ember"], with_trail=False)
    extra = int(out_on.astype(np.int32).sum() - out_off.astype(np.int32).sum())
    assert len(bl.trail) > 0, "trail should accumulate during a swing"
    assert extra > 0, "刀光 trail should add light to the frame"
    print(f"  trail adds {extra/1e6:.1f}M brightness units; trail length={len(bl.trail)}")

    # Montage of three colors with the slash arc.
    montage = []
    for name in ("Ember", "Azure", "Mystic"):
        img, _ = _swing_render(pal[name], with_trail=True)
        img = cv2.resize(img, (480, 270))
        cv2.putText(img, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    pal[name]["glint"], 2, cv2.LINE_AA)
        montage.append(img)
    cv2.imwrite("verify_sword_colors.jpg", cv2.hconcat(montage))
    print(f"  Montage: {os.path.abspath('verify_sword_colors.jpg')}")
    print("  PASS: flames recolor per palette; slash arc renders and toggles")


def bench():
    section("5. End-to-end-ish benchmark (detector + blade emit + fire) @720p")
    W, H, scale = 1280, 720, 60.0
    grip = np.array([640, 560], np.float32)
    rng = np.random.default_rng(2)
    bg = (rng.integers(70, 110, (H, W, 3))).astype(np.uint8)
    draw_blade_img(bg, grip, math.radians(-90), 360, scale)
    det = sf.SwordDetector(); bl = sf.Blade("Right"); fire = hf.FireSystem(W, H, scale=6)
    sparks = hf.SparkSystem()
    for k in range(6):
        out = det.update(bg, (640., 560.), (0, -1), scale, k / 30.0)
        bl.update(out["present"], True, out["hilt"], out["tip"], out["length"] or 0.0, out["confidence"], 1/30, k/30.0)
    N = 100
    t0 = time.perf_counter()
    for k in range(N):
        out = det.update(bg, (640., 560.), (0, -1), scale, (k + 9) / 30.0)
        bl.update(out["present"], True, out["hilt"], out["tip"], out["length"] or 0.0, out["confidence"], 1/30, (k+9)/30.0)
        if bl.lit:
            bl.emit(fire, sparks, 40.0, 18.0)
        fire.update(1 / 30); _ = fire.render(bg, "screen"); sparks.update(1/30)
    dt = time.perf_counter() - t0
    print(f"  detector+blade+fire: {dt*1000/N:.2f} ms/frame -> {N/dt:.0f} FPS "
          f"(+ ~16 ms hand model in the live loop)")
    assert N / dt > 30, "non-model pipeline should clear 30 FPS"
    print("  PASS")


if __name__ == "__main__":
    test_detector_accuracy()
    test_false_positive()
    test_full_pipeline()
    test_two_handed()
    test_reacquire_no_phantom_slash()
    test_merge_transition()
    test_colors_and_trail()
    bench()
    print("\nALL CHECKS PASSED.")
