#!/usr/bin/env python3
"""AI basketball shooting coach — analyze a practice video.

Pipeline:
    video -> per-frame ball (MediaPipe ObjectDetector + color fallback) + pose
             (MediaPipe PoseLandmarker)
          -> shot segmentation + release/balance/upper-body metrics + make/miss
          -> per-shot CSV/JSON, an annotated video, a session summary (plots),
             and plain-language coaching feedback.

The rim is a static object on a fixed camera, so it is set once by calibration
(manual click or an auto-detect attempt) rather than detected every frame.

Examples
    # one-time: click the left then right rim edge on the first frame, save it
    python3 analyze_shots.py practice.mp4 --calibrate --calib rim.json

    # analyze using a saved rim calibration
    python3 analyze_shots.py practice.mp4 --calib rim.json --out-dir out/

    # baseline/sideline camera (horizontal misses become short/long)
    python3 analyze_shots.py practice.mp4 --calib rim.json --camera-view side

    # add a natural-language coaching pass (needs ANTHROPIC_API_KEY + `pip install anthropic`)
    python3 analyze_shots.py practice.mp4 --calib rim.json --llm
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from shot_coach import config as C
from shot_coach import detect, pose, analysis, session, feedback, annotate


def _sample_frames(cap, n=8):
    """Grab up to n evenly spaced frames for rim auto-detection."""
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if total <= 0:
        ok, f = cap.read()
        if ok:
            frames.append(f)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return frames
    idxs = np.linspace(0, max(0, total - 1), min(n, total)).astype(int)
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return frames


def _resolve_rim(args, cap):
    """Return a RimModel from --calibrate / --calib / auto-detect, or exit."""
    if args.calibrate:
        rim = detect.calibrate_interactive(args.video)
        if args.calib:
            detect.save_calibration(args.calib, rim)
            print(f"Saved rim calibration -> {args.calib}")
        return rim
    if args.calib and os.path.exists(args.calib):
        rim = detect.load_calibration(args.calib)
        print(f"Loaded rim calibration from {args.calib} "
              f"(cx={rim.cx:.0f}, cy={rim.cy:.0f}, width={rim.width:.0f}px)")
        return rim
    print("No calibration supplied; attempting automatic rim detection...")
    rim = detect.auto_detect_rim(_sample_frames(cap))
    if rim is not None:
        print(f"Auto-detected rim at cx={rim.cx:.0f}, cy={rim.cy:.0f}, "
              f"width={rim.width:.0f}px (approximate).")
        if args.calib:
            detect.save_calibration(args.calib, rim)
        return rim
    sys.exit(
        "Could not locate the rim automatically. Re-run with --calibrate to click "
        "the rim edges on the first frame, e.g.:\n"
        f"    python3 analyze_shots.py {args.video} --calibrate --calib rim.json"
    )


def main():
    ap = argparse.ArgumentParser(description="Analyze a basketball shooting video.")
    ap.add_argument("video", help="path to the practice video")
    ap.add_argument("--out-dir", default="shot_coach_out", help="output directory")
    ap.add_argument("--calib", default=None, help="rim calibration JSON (load or save)")
    ap.add_argument("--calibrate", action="store_true",
                    help="interactively click the rim, then save to --calib")
    ap.add_argument("--camera-view", choices=["front", "side"], default=None,
                    help="front/baseline (left-right misses) or side (short-long)")
    ap.add_argument("--no-video", action="store_true", help="skip the annotated video")
    ap.add_argument("--llm", action="store_true",
                    help="add an Anthropic LLM coaching pass (needs API key)")
    ap.add_argument("--max-frames", type=int, default=0, help="cap frames (debug)")
    ap.add_argument("--ball-score", type=float, default=C.DEFAULT_BALL_SCORE,
                    help="min detector score for the ball")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"Video not found: {args.video}")
    os.makedirs(args.out_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"Video: {args.video}  {W}x{H} @ {fps:.1f}fps  {total} frames")

    rim = _resolve_rim(args, cap)
    if args.camera_view:
        rim.camera_view = args.camera_view

    ball_det = detect.BallDetector(min_score=args.ball_score, running_mode="video")
    pose_est = pose.PoseEstimator(running_mode="video")

    balls, poses = [], []
    print("Detecting ball + pose per frame...")
    t0 = time.time()
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = fidx / fps
        b = ball_det.detect(frame, fidx, t)
        if b is not None:
            balls.append(b)
        p = pose_est.detect(frame, fidx, t)
        if p is not None:
            poses.append(p)
        fidx += 1
        if fidx % 100 == 0:
            print(f"  {fidx} frames  ({len(balls)} ball / {len(poses)} pose)")
        if args.max_frames and fidx >= args.max_frames:
            break
    cap.release()
    ball_det.close()
    pose_est.close()
    print(f"  processed {fidx} frames in {time.time()-t0:.1f}s "
          f"({len(balls)} ball, {len(poses)} pose detections)")

    shots, windows = analysis.analyze(balls, poses, rim, fps,
                                      camera_view=rim.camera_view)
    print(f"Segmented {len(shots)} shot(s).")

    # ---- structured outputs ----------------------------------------------
    summary = session.aggregate(shots)
    csv_path = os.path.join(args.out_dir, "shots.csv")
    json_path = os.path.join(args.out_dir, "session.json")
    session.write_csv(csv_path, shots)
    session.write_json(json_path, shots, summary, rim)

    fb = feedback.generate_feedback(shots, summary, rim=rim, use_llm=args.llm)
    with open(os.path.join(args.out_dir, "coaching.json"), "w") as f:
        json.dump(fb, f, indent=2)

    plots = annotate.summary_plots(summary, shots, rim, args.out_dir)

    ann_path = None
    if not args.no_video and shots:
        ann_path = os.path.join(args.out_dir, "annotated.mp4")
        print("Rendering annotated video...")
        try:
            annotate.annotate_video(args.video, ann_path, balls, poses, rim,
                                    windows, shots)
        except Exception as e:                       # don't lose the metrics over a codec
            print(f"  (annotated video failed: {e})")
            ann_path = None

    _print_report(shots, summary, fb, args.out_dir, csv_path, json_path, plots, ann_path)


def _print_report(shots, summary, fb, out_dir, csv_path, json_path, plots, ann_path):
    print("\n" + "=" * 64)
    print("SESSION SUMMARY")
    print("=" * 64)
    print(f"  shots: {summary['n_shots']}   makes: {summary['n_makes']}   "
          f"make%: {summary['make_pct']:.0f}")
    if summary.get("by_miss_type"):
        misses = {k: v for k, v in summary["by_miss_type"].items() if k != "make"}
        if misses:
            print("  misses: " + ", ".join(f"{k}={v}" for k, v in misses.items()))
    dist = summary.get("distributions", {})
    ra = dist.get("release_angle_deg", {})
    if ra.get("mean") is not None:
        print(f"  release angle: {ra['mean']:.1f} deg (sd {ra.get('std') or 0:.1f})")

    if shots:
        print("\n  per-shot:")
        print("   id  zone               make  miss   relAng  t2r   lean  flare")
        for s in shots:
            r = s.to_row()
            print(f"   {r['shot_id']:>2}  {str(r['zone'])[:17]:<17}  "
                  f"{'Y' if r['make'] else '.':^4}  {str(r['miss_type'])[:5]:<5}  "
                  f"{_f(r['release_angle_deg']):>6}  {_f(r['time_to_release_s']):>4}  "
                  f"{_f(r['lateral_lean_deg']):>5}  {_f(r['elbow_flare_deg']):>5}")

    print("\n" + "=" * 64)
    print(f"COACHING  (source: {fb.get('source')})")
    print("=" * 64)
    print("  " + (fb.get("summary_text") or "").replace("\n", "\n  "))
    for i, issue in enumerate(fb.get("issues", []), 1):
        print(f"\n  {i}. [{issue.get('severity','')}] {issue.get('title','')}")
        print(f"     {issue.get('detail','')}")
    if fb.get("drills"):
        print("\n  Drills:")
        for d in fb["drills"]:
            print(f"   - {d.get('name','')}: {d.get('detail','')}")

    print("\n" + "=" * 64)
    print("OUTPUTS")
    print("=" * 64)
    print(f"  per-shot CSV : {csv_path}")
    print(f"  session JSON : {json_path}")
    print(f"  coaching     : {os.path.join(out_dir, 'coaching.json')}")
    for p in plots:
        print(f"  plot         : {p}")
    if ann_path:
        print(f"  annotated    : {ann_path}")


def _f(v):
    return "-" if v is None else f"{v:g}"


if __name__ == "__main__":
    main()
