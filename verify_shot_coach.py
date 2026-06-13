#!/usr/bin/env python3
"""Offline verification for the shot_coach pipeline (no camera, no real footage).

Mirrors the repo's verify_*.py pattern: it exercises the whole analysis pipeline
on synthetic data whose ground truth is known, and asserts the metrics are
recovered. Then it smoke-tests the output layers (CSV/JSON, summary plots,
annotated frames) and the detectors.

    python3 verify_shot_coach.py

What is and isn't covered:
  * Tracking, segmentation, release/outcome/body metrics, session aggregation
    and the rules-based coaching layer are checked numerically against planted
    values -- this is the real correctness gate.
  * Ball/pose *detection on real footage* can only be exercised by running the
    CLI on a real clip (camera access / a real video can't be granted here),
    exactly like the camera demos in this repo. We still construct the detectors
    against the downloaded models and run the classical ball detector on a
    drawn ball so the detection plumbing is checked.
"""

import os
import sys
import tempfile

import numpy as np
import cv2

from shot_coach import config as C
from shot_coach import synth, analysis, session, feedback, annotate, live
from shot_coach.types import (BallObs, PoseObs, RimModel, Outcome,
                              ReleaseMetrics, BodyMetrics, ShotMetrics)

FAILURES = []


def section(t):
    print("\n" + "=" * 64 + f"\n{t}\n" + "=" * 64)


def check(cond, msg):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        FAILURES.append(msg)
    return cond


def approx(a, b, tol, msg):
    ok = a is not None and b is not None and abs(float(a) - float(b)) <= tol
    extra = "" if ok else f"  (got {a}, want {b} +/-{tol})"
    return check(ok, msg + extra)


# ===========================================================================
# 1. Tracking + segmentation + per-shot metrics vs ground truth
# ===========================================================================
def test_pipeline():
    section("1. Analysis pipeline on synthetic shots (vs ground truth)")
    specs = [
        # a centered make, planted clean mechanics
        synth.ShotSpec(handedness="R", release_x_ft=6.0, apex_above_rim_ft=3.0,
                       crossing_offset_ft=0.0, lateral_lean_deg=0.0,
                       base_width_ratio=1.30, elbow_flare_deg=5.0),
        # a clear miss left of center, with a planted lean
        synth.ShotSpec(handedness="R", release_x_ft=-7.0, apex_above_rim_ft=3.2,
                       crossing_offset_ft=-1.2, lateral_lean_deg=7.0,
                       base_width_ratio=1.5, elbow_flare_deg=10.0),
        # a clear miss right of center
        synth.ShotSpec(handedness="R", release_x_ft=4.0, apex_above_rim_ft=2.8,
                       crossing_offset_ft=1.2, lateral_lean_deg=-5.0,
                       base_width_ratio=1.2, elbow_flare_deg=6.0),
        # a short shot whose arc never reaches the rim plane
        synth.ShotSpec(handedness="R", release_x_ft=0.0, apex_above_rim_ft=-0.5,
                       crossing_offset_ft=0.0, lateral_lean_deg=0.0),
    ]
    sess = synth.make_session(specs, fps=60.0)
    shots, windows = analysis.analyze(sess.balls, sess.poses, sess.rim, sess.fps)

    if not check(len(shots) == len(specs),
                 f"detected {len(shots)} shots (expected {len(specs)})"):
        return shots, sess  # downstream asserts would index out of range

    for i, (shot, gt) in enumerate(zip(shots, sess.gts)):
        print(f"  -- shot {i}: outcome={shot.outcome.miss_type} "
              f"(gt {gt.miss_type}); rel_angle={shot.release.release_angle_deg:.1f} "
              f"(gt {gt.release_angle_deg:.1f}); lean={shot.body.lateral_lean_deg:.1f} "
              f"(gt {gt.spec.lateral_lean_deg:.1f}); flare={shot.body.elbow_flare_deg:.1f} "
              f"(gt {gt.spec.elbow_flare_deg:.1f}); base={shot.body.base_width_ratio:.2f} "
              f"(gt {gt.spec.base_width_ratio:.2f})")

        check(shot.outcome.miss_type == gt.miss_type,
              f"shot {i}: outcome '{shot.outcome.miss_type}' == '{gt.miss_type}'")
        check(shot.outcome.make == gt.make, f"shot {i}: make flag matches")
        approx(shot.release.release_angle_deg, gt.release_angle_deg, 2.5,
               f"shot {i}: release angle")
        approx(shot.release.release_speed_px_s, gt.release_speed_px_s,
               0.08 * gt.release_speed_px_s, f"shot {i}: release speed")
        approx(shot.body.lateral_lean_deg, gt.spec.lateral_lean_deg, 2.0,
               f"shot {i}: lateral lean (signed)")
        approx(shot.body.base_width_ratio, gt.spec.base_width_ratio, 0.12,
               f"shot {i}: base width ratio")
        approx(abs(shot.body.elbow_flare_deg), gt.spec.elbow_flare_deg, 2.5,
               f"shot {i}: elbow flare magnitude")
        approx(shot.release.time_to_release, gt.spec.gather_s, 0.06,
               f"shot {i}: time to release")
        check(shot.release.release_height_ratio > 1.0,
              f"shot {i}: release above head (ratio "
              f"{shot.release.release_height_ratio:.2f} > 1.0)")
        check(np.isfinite(shot.body.forward_lean_deg),
              f"shot {i}: forward-lean proxy is finite")
        check(np.isfinite(shot.body.followthrough_hold_s)
              and shot.body.followthrough_hold_s >= 0,
              f"shot {i}: follow-through hold finite "
              f"({shot.body.followthrough_hold_s:.2f}s)")
        if gt.make or gt.miss_type in ("left", "right"):
            check(shot.release.entry_angle_deg is not None,
                  f"shot {i}: entry angle computed")
    return shots, sess


# ===========================================================================
# 2. Session aggregation + rules-based coaching (planted flaw must surface)
# ===========================================================================
def _mk_shot(sid, make, miss_type, rel_angle, lean, flare, ttr=0.6,
             zone="wing_or_corner_3", handed="R"):
    o = Outcome(make=make, miss_type=miss_type,
                cross_x=640.0, cross_offset_px=0.0 if make else (-25.0 if miss_type == "left" else 25.0),
                cross_offset_rim=0.0 if make else (-1.3 if miss_type == "left" else 1.3),
                confidence=0.8)
    r = ReleaseMetrics(t_release=float(sid), time_to_release=ttr,
                       release_cx=600.0, release_cy=210.0,
                       release_height_px=200.0, standing_height_px=170.0,
                       release_height_ratio=1.18, release_angle_deg=rel_angle,
                       release_speed_px_s=540.0, release_speed_ft_s=20.0,
                       apex_cy=70.0, apex_height_px=346.0,
                       entry_angle_deg=rel_angle - 6.0)
    b = BodyMetrics(foot_symmetry=0.02, base_width_ratio=1.3, lateral_lean_deg=lean,
                    forward_lean_deg=1.0, elbow_flare_deg=flare, guide_hand_sep=0.4,
                    followthrough_hold_s=0.5, wrist_snap_deg=150.0)
    return ShotMetrics(shot_id=sid, handedness=handed, zone=zone, distance_ft=22.0,
                       outcome=o, release=r, body=b, confidence=0.8)


def test_session_and_feedback():
    section("2. Session aggregation + rules-based coaching")
    # Planted flaw: misses lean left and have a flat release; makes are clean.
    shots = []
    sid = 0
    for _ in range(6):  # makes: clean, good arc
        shots.append(_mk_shot(sid, True, "make", rel_angle=51.0, lean=0.5, flare=4.0))
        sid += 1
    for _ in range(6):  # misses: leaning left + flat arc
        shots.append(_mk_shot(sid, False, "left", rel_angle=39.0, lean=-9.0, flare=5.0))
        sid += 1

    summary = session.aggregate(shots)
    check(summary["n_shots"] == 12 and summary["n_makes"] == 6,
          f"summary counts (n={summary['n_shots']}, makes={summary['n_makes']})")
    check(abs(summary["make_pct"] - 50.0) < 1e-6, "make_pct == 50%")
    # correlation between miss and lean should be non-trivial and signed
    lean_corr = summary["correlations"].get("lateral_lean_deg", {})
    check(isinstance(lean_corr, dict) and "r" in lean_corr,
          "correlations carry {r,n} shape")

    fb = feedback.generate_feedback(shots, summary, rim=None, use_llm=False)
    check(fb["source"] == "rules", "feedback source is rules (no LLM)")
    blob = " ".join(
        (i.get("title", "") + " " + i.get("detail", "") + " " + i.get("metric", ""))
        for i in fb["issues"]
    ).lower()
    print("  issues surfaced:", [i["title"] for i in fb["issues"]])
    check(len(fb["issues"]) >= 1, "at least one issue surfaced")
    check("lean" in blob or "left" in blob, "lean / directional flaw surfaced")
    check("arc" in blob or "angle" in blob or "release" in blob,
          "flat-arc / release flaw surfaced")
    check(len(fb["drills"]) >= 1 and bool(fb["summary_text"]),
          "drills + coach note present")

    # small-sample guard
    fb_small = feedback.generate_feedback(shots[:1], session.aggregate(shots[:1]))
    check(fb_small["issues"] == [] and "not enough" in fb_small["summary_text"].lower(),
          "graceful 'not enough data' on a 1-shot session")
    return shots, summary


# ===========================================================================
# 3. Output artifacts: CSV / JSON / summary plots / annotated frames
# ===========================================================================
def test_outputs(shots, summary, sess):
    section("3. Output artifacts (CSV / JSON / plots / annotated video)")
    out = tempfile.mkdtemp(prefix="shotcoach_")
    csv_path = os.path.join(out, "shots.csv")
    json_path = os.path.join(out, "session.json")

    session.write_csv(csv_path, shots)
    session.write_json(json_path, shots, summary, sess.rim)
    check(os.path.getsize(csv_path) > 0, f"CSV written ({csv_path})")
    with open(csv_path) as f:
        header = f.readline().strip().split(",")
    check(header == list(__import__("shot_coach").types.CSV_COLUMNS),
          "CSV header matches CSV_COLUMNS")
    import json as _json
    with open(json_path) as f:
        bundle = _json.load(f)
    check(set(bundle) >= {"rim", "summary", "shots"}, "JSON bundle has rim/summary/shots")
    check(len(bundle["shots"]) == len(shots), "JSON has one row per shot")

    plots = annotate.summary_plots(summary, shots, sess.rim, out, prefix="sess")
    check(len(plots) >= 3 and all(os.path.getsize(p) > 0 for p in plots),
          f"summary plots written ({len(plots)} PNGs)")

    # render_overlay on a blank frame (no real video needed)
    W, H = sess.size
    frame = np.zeros((H, W, 3), np.uint8)
    real_shots, windows = analysis.analyze(sess.balls, sess.poses, sess.rim, sess.fps)
    bbf = analysis.ball_by_frame(sess.balls)
    pbf = analysis.pose_by_frame(sess.poses)
    fidx = sess.gts[0].release_frame
    overlaid = annotate.render_overlay(frame, fidx, bbf, pbf, sess.rim,
                                       windows, real_shots)
    check(overlaid is not None and overlaid.shape == frame.shape
          and overlaid.sum() > 0, "render_overlay draws on a blank frame")

    # annotate_video end-to-end on a tiny generated clip
    vid = os.path.join(out, "raw.mp4")
    _write_synthetic_clip(vid, sess, n_frames=60)
    if os.path.getsize(vid) > 0:
        ann = annotate.annotate_video(vid, os.path.join(out, "annotated.mp4"),
                                      sess.balls, sess.poses, sess.rim,
                                      windows, real_shots)
        check(os.path.exists(ann) and os.path.getsize(ann) > 0,
              f"annotate_video produced an output ({ann})")
    else:
        print("  [SKIP] could not write a test clip (no mp4 encoder)")
    print(f"  artifacts in: {out}")


def _write_synthetic_clip(path, sess, n_frames=60):
    W, H = sess.size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, sess.fps, (W, H))
    if not vw.isOpened():
        return
    bbf = analysis.ball_by_frame(sess.balls)
    for f in range(n_frames):
        frame = np.full((H, W, 3), 30, np.uint8)
        b = bbf.get(f)
        if b is not None:
            cv2.circle(frame, (int(b.cx), int(b.cy)), max(3, int(b.r)),
                       (0, 140, 255), -1)
        vw.write(frame)
    vw.release()


# ===========================================================================
# 4. Detector plumbing (models load; classical ball detector finds a ball)
# ===========================================================================
def test_detectors():
    section("4. Detector plumbing")
    from shot_coach import detect, pose

    # classical color detector on a drawn orange ball
    frame = np.full((480, 640, 3), 25, np.uint8)
    cv2.circle(frame, (320, 240), 22, (0, 120, 235), -1)  # BGR orange
    obs = detect.detect_ball_color(frame, 0, 0.0)
    check(obs is not None, "classical detector finds a drawn orange ball")
    if obs is not None:
        approx(obs.cx, 320, 25, "  detected ball cx near drawn center")
        approx(obs.cy, 240, 25, "  detected ball cy near drawn center")
    check(detect.detect_ball_color(np.zeros((480, 640, 3), np.uint8), 0, 0.0) is None,
          "classical detector returns None on a blank frame")

    # calibration round-trip
    out = tempfile.mkdtemp(prefix="shotcoach_cal_")
    cal = os.path.join(out, "rim.json")
    rim = RimModel(cx=640, cy=150, width=40, backboard=(530, 60, 220, 120),
                   px_per_ft=None, camera_view="front", source="manual")
    detect.save_calibration(cal, rim)
    rim2 = detect.load_calibration(cal)
    check(abs(rim2.cx - 640) < 1e-6 and abs(rim2.width - 40) < 1e-6,
          "calibration round-trips cx/width")
    check(rim2.px_per_ft is not None and abs(rim2.px_per_ft - 40 / C.RIM_DIAMETER_FT) < 1e-6,
          "px_per_ft defaulted from rim width on load")

    # models construct (smoke) -- detection on real footage is a manual step
    if C.have_object_model():
        bd = detect.BallDetector(running_mode="image")
        check(True, "BallDetector constructs against efficientdet_lite2")
        bd.close()
    else:
        print("  [SKIP] object model missing")
    if C.have_pose_model():
        pe = pose.PoseEstimator(running_mode="image")
        res = pe.detect(np.zeros((480, 640, 3), np.uint8), 0, 0.0)
        check(res is None, "PoseEstimator runs; no pose in a blank frame (expected)")
        pe.close()
    else:
        print("  [SKIP] pose model missing")


def test_live_matches_batch():
    section("5. Live (streaming) tracker == batch analysis")
    specs = [
        synth.ShotSpec(handedness="R", release_x_ft=6.0, apex_above_rim_ft=3.0,
                       crossing_offset_ft=0.0),
        synth.ShotSpec(handedness="R", release_x_ft=-7.0, apex_above_rim_ft=3.2,
                       crossing_offset_ft=-1.2, lateral_lean_deg=7.0),
        synth.ShotSpec(handedness="R", release_x_ft=4.0, apex_above_rim_ft=2.8,
                       crossing_offset_ft=1.2),
        synth.ShotSpec(handedness="R", release_x_ft=0.0, apex_above_rim_ft=-0.5),
    ]
    sess = synth.make_session(specs, fps=60.0)
    batch, _ = analysis.analyze(sess.balls, sess.poses, sess.rim, sess.fps)
    streamed = live.replay(sess.balls, sess.poses, sess.rim, sess.fps)

    check(len(streamed) == len(batch) == len(specs),
          f"live found {len(streamed)} shots, batch {len(batch)} (expected {len(specs)})")
    n = min(len(streamed), len(batch))
    for i in range(n):
        s, b = streamed[i], batch[i]
        check(s.outcome.miss_type == b.outcome.miss_type,
              f"shot {i}: live outcome '{s.outcome.miss_type}' == batch '{b.outcome.miss_type}'")
        approx(s.release.release_angle_deg, b.release.release_angle_deg, 1.0,
               f"shot {i}: live release angle == batch")
        approx(s.body.lateral_lean_deg, b.body.lateral_lean_deg, 1.0,
               f"shot {i}: live lean == batch")

    # incremental emission: the tracker must return a shot exactly once, in order
    tr = live.LiveShotTracker(sess.rim, sess.fps)
    bbf = {b.frame: b for b in sess.balls}
    pbf = {p.frame: p for p in sess.poses}
    emitted = []
    last = max(bbf) + 2
    for f in range(last + 1):
        r = tr.update(f, f / sess.fps, bbf.get(f), pbf.get(f))
        if r is not None:
            emitted.append(r.shot_id)
    check(emitted == list(range(len(specs))),
          f"shots emitted once, in order: {emitted}")


if __name__ == "__main__":
    shots, sess = test_pipeline()
    fb_shots, summary = test_session_and_feedback()
    test_outputs(fb_shots, summary, sess)
    test_detectors()
    test_live_matches_batch()

    print("\n" + "=" * 64)
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for m in FAILURES:
            if m:
                print("  -", m)
        sys.exit(1)
    print("ALL CHECKS PASSED.")
