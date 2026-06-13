#!/usr/bin/env python3
"""Real-time AI basketball shooting coach — MacBook camera.

Point the camera at the hoop with the shooter and ball in frame, calibrate the
rim once (click its left then right edge), and shoot. Each made/missed attempt
is detected live and its mechanics (release angle, lean, elbow flare, make/miss,
...) are read out on screen. On quit it writes the full session (CSV/JSON +
summary plots + coaching) just like `analyze_shots.py`.

Architecture: pose + ball inference is ~7 FPS on CPU, so it runs on a background
thread while the main thread displays the camera at full frame rate using the
latest available detections — smooth video, decoupled analysis. The streaming
shot detector (`shot_coach.live.LiveShotTracker`) hands each completed shot to
the same analysis used offline, so live metrics match recorded-file metrics.

Run
    python3 live_coach.py                       # default camera, calibrate on start
    python3 live_coach.py --calib rim.json      # reuse a saved rim calibration
    python3 live_coach.py --camera 1 --fast     # other camera + lighter/faster models
    python3 live_coach.py --out-dir session/    # save metrics + plots + coaching on quit

Controls (window focused)
    q / ESC quit (and save)   c  recalibrate the rim   r  reset the session
    h  toggle HUD             s  toggle skeleton        m  toggle mirror
"""

import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np

from shot_coach import config as C
from shot_coach import detect, pose, session, feedback, annotate
from shot_coach.live import LiveShotTracker
from shot_coach.types import RimModel


# ===========================================================================
# Background inference worker — owns the detectors + the live tracker.
# ===========================================================================
class InferenceWorker(threading.Thread):
    """Consumes the most-recent camera frame, runs pose + ball detection and the
    streaming shot tracker, and publishes the latest results for the UI thread."""

    def __init__(self, rim, fps, fast=False):
        super().__init__(daemon=True)
        self.rim = rim
        self.fps = fps
        pose_path = C.POSE_LITE_PATH if (fast and os.path.exists(C.POSE_LITE_PATH)) else C.POSE_MODEL_PATH
        obj_path = C.OBJECT_LITE_PATH if (fast and os.path.exists(C.OBJECT_LITE_PATH)) else C.OBJECT_MODEL_PATH
        self.pose_est = pose.PoseEstimator(model_path=pose_path, running_mode="video")
        self.ball_det = detect.BallDetector(object_model_path=obj_path, running_mode="video")
        self.tracker = LiveShotTracker(rim, fps)

        self._lock = threading.Lock()
        self._in_frame = None          # (frame, idx, t) pending input
        self._in_idx = -1
        self._stop_evt = threading.Event()   # NOT _stop: that shadows Thread._stop()

        # published results (read by the UI thread under _lock)
        self.latest_ball = None
        self.latest_pose = None
        self.last_shot = None
        self.last_shot_time = 0.0
        self.infer_fps = 0.0
        self.processed_idx = -1        # last camera-frame index the worker finished

    def submit(self, frame, idx, t):
        with self._lock:
            self._in_frame = frame
            self._in_idx = idx
            self._in_t = t

    def snapshot(self):
        """Thread-safe copy of what the UI needs to draw."""
        with self._lock:
            return {
                "ball": self.latest_ball,
                "pose": self.latest_pose,
                "last_shot": self.last_shot,
                "last_shot_age": time.monotonic() - self.last_shot_time,
                "n_shots": len(self.tracker.shots),
                "n_makes": sum(1 for s in self.tracker.shots if s.outcome.make),
                "in_flight": self.tracker.in_flight,
                "trail": self.tracker.active_trail(self._in_idx),
                "infer_fps": self.infer_fps,
            }

    def stop(self):
        self._stop_evt.set()

    def run(self):
        processed = -1
        ema = None
        while not self._stop_evt.is_set():
            with self._lock:
                frame = None if self._in_frame is None else self._in_frame
                idx, t = self._in_idx, getattr(self, "_in_t", 0.0)
            if frame is None or idx == processed:
                time.sleep(0.002)
                continue
            processed = idx
            t0 = time.perf_counter()
            # Detection is the slow part (~140ms) and touches no shared state -> run
            # it OUTSIDE the lock. The tracker mutates shared buffers (ball_hist,
            # shots) that the UI thread reads, so its update + the publish run UNDER
            # the lock the UI snapshots with (prevents a deque-mutated-during-read race).
            ball = self.ball_det.detect(frame, idx, t)
            pse = self.pose_est.detect(frame, idx, t)
            dt = time.perf_counter() - t0
            ema = dt if ema is None else 0.8 * ema + 0.2 * dt
            with self._lock:
                shot = self.tracker.update(idx, t, ball, pse)
                self.latest_ball = ball
                self.latest_pose = pse
                self.infer_fps = (1.0 / ema) if ema and ema > 1e-6 else 0.0
                if shot is not None:
                    self.last_shot = shot
                    self.last_shot_time = time.monotonic()
                self.processed_idx = idx

    def close(self):
        self.pose_est.close()
        self.ball_det.close()


# ===========================================================================
# Live rim calibration (click left then right rim edge)
# ===========================================================================
def calibrate_live(cap, win, mirror, camera_view):
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))

    cv2.setMouseCallback(win, on_mouse)
    print("Calibration: click the LEFT rim edge, then the RIGHT rim edge "
          "(press ESC to cancel).")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if mirror:
            frame = cv2.flip(frame, 1)
        for i, p in enumerate(clicks):
            cv2.circle(frame, p, 6, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, ["LEFT", "RIGHT"][i], (p[0] + 8, p[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)
        msg = ("Click LEFT rim edge" if len(clicks) == 0 else
               "Click RIGHT rim edge" if len(clicks) == 1 else "Got it!")
        cv2.putText(frame, f"CALIBRATE RIM — {msg}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cv2.setMouseCallback(win, lambda *a: None)
            return None
        if len(clicks) == 2:
            cv2.imshow(win, frame)
            cv2.waitKey(300)
            break
    cv2.setMouseCallback(win, lambda *a: None)
    (x1, y1), (x2, y2) = clicks
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max(8.0, abs(x2 - x1))
    return RimModel(cx=cx, cy=cy, width=width,
                    backboard=(cx - width * 2, cy - width * 3, width * 4, width * 3),
                    px_per_ft=width / C.RIM_DIAMETER_FT,
                    camera_view=camera_view or "front", source="manual")


# ===========================================================================
# HUD
# ===========================================================================
def draw_hud(frame, snap, view, infer_fps, disp_fps):
    h, w = frame.shape[:2]
    x0, y0, pw, ph = 10, 10, 330, 150
    panel = frame[y0:y0 + ph, x0:x0 + pw].copy()
    cv2.addWeighted(np.zeros_like(panel), 0.55, panel, 0.45, 0, panel)
    frame[y0:y0 + ph, x0:x0 + pw] = panel
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (120, 120, 120), 1)

    n, mk = snap["n_shots"], snap["n_makes"]
    pct = (100.0 * mk / n) if n else 0.0
    cv2.putText(frame, "SHOOTING COACH", (x0 + 12, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 180, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Shots {n}   Makes {mk}   {pct:.0f}%",
                (x0 + 12, y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (230, 230, 230), 1, cv2.LINE_AA)
    state = "IN FLIGHT" if snap["in_flight"] else "ready"
    col = (0, 215, 255) if snap["in_flight"] else (160, 160, 160)
    cv2.putText(frame, f"[{state}]  view={view}", (x0 + 12, y0 + 76),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    ls = snap["last_shot"]
    if ls is not None:
        r = ls.to_row()
        res = "MAKE" if r["make"] else f"MISS ({r['miss_type']})"
        rc = (90, 230, 120) if r["make"] else (90, 130, 240)
        cv2.putText(frame, f"Last: {res}", (x0 + 12, y0 + 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, rc, 2, cv2.LINE_AA)
        cv2.putText(frame,
                    f"arc {_g(r['release_angle_deg'])}d  lean {_g(r['lateral_lean_deg'])}d"
                    f"  t2r {_g(r['time_to_release_s'])}s",
                    (x0 + 12, y0 + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(frame, "q quit  c calib  r reset  h hud  s skel  m mirror",
                (x0 + 12, y0 + ph - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (190, 190, 190), 1, cv2.LINE_AA)

    cv2.putText(frame, f"{disp_fps:4.0f} fps  (infer {infer_fps:3.0f})",
                (w - 220, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 255, 180), 2, cv2.LINE_AA)


def _g(v):
    return "-" if v is None else f"{v:g}"


def draw_last_shot_banner(frame, snap):
    ls, age = snap["last_shot"], snap["last_shot_age"]
    if ls is None or age > 2.5:
        return
    r = ls.to_row()
    alpha = max(0.0, 1.0 - age / 2.5)
    txt = ("MAKE!" if r["make"] else f"MISS — {r['miss_type']}")
    size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)[0]
    x = (frame.shape[1] - size[0]) // 2
    col = ((40, int(220 * alpha) + 30, 60) if r["make"]
           else (60, 60, int(220 * alpha) + 30))
    cv2.putText(frame, txt, (x, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3, cv2.LINE_AA)


# ===========================================================================
def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def save_session(out_dir, tracker, rim, use_llm):
    shots = tracker.shots
    os.makedirs(out_dir, exist_ok=True)
    summary = session.aggregate(shots)
    session.write_csv(os.path.join(out_dir, "shots.csv"), shots)
    session.write_json(os.path.join(out_dir, "session.json"), shots, summary, rim)
    fb = feedback.generate_feedback(shots, summary, rim=rim, use_llm=use_llm)
    import json
    with open(os.path.join(out_dir, "coaching.json"), "w") as f:
        json.dump(fb, f, indent=2)
    try:
        annotate.summary_plots(summary, shots, rim, out_dir)
    except Exception as e:
        print(f"(summary plots failed: {e})")
    print(f"\nSaved {len(shots)} shot(s) to {out_dir}/  "
          f"(make% {summary['make_pct']:.0f})")
    if fb.get("summary_text"):
        print("\nCoach: " + fb["summary_text"])
    for i in fb.get("issues", []):
        print(f"  - {i.get('title','')}: {i.get('detail','')}")


def main():
    ap = argparse.ArgumentParser(description="Real-time basketball shooting coach (camera).")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calib", default=None, help="rim calibration JSON (load/save)")
    ap.add_argument("--camera-view", choices=["front", "side"], default="front")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="use lighter/faster models if present (pose_lite, efficientdet_lite0)")
    ap.add_argument("--out-dir", default="shot_coach_live", help="where to save the session on quit")
    ap.add_argument("--llm", action="store_true", help="LLM coaching on the saved session")
    args = ap.parse_args()

    cap = open_camera(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Grant camera access in "
                 "System Settings > Privacy & Security > Camera, then relaunch.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = "Basketball Shooting Coach"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    mirror = not args.no_mirror

    # ---- rim ----
    rim = None
    if args.calib and os.path.exists(args.calib):
        rim = detect.load_calibration(args.calib)
        if args.camera_view:
            rim.camera_view = args.camera_view
        print(f"Loaded rim calibration from {args.calib}.")
    if rim is None:
        rim = calibrate_live(cap, win, mirror, args.camera_view)
        if rim is None:
            cap.release(); cv2.destroyAllWindows()
            sys.exit("Calibration cancelled.")
        if args.calib:
            detect.save_calibration(args.calib, rim)
            print(f"Saved rim calibration -> {args.calib}")

    worker = InferenceWorker(rim, fps, fast=args.fast)
    worker.start()

    show_hud, show_skel = True, True
    idx = 0
    t_prev = time.monotonic()
    disp_fps = 0.0
    print("Live coaching started. Shoot! (q to quit and save)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                cv2.waitKey(5)
                continue
            if mirror:
                frame = cv2.flip(frame, 1)
            t = idx / fps
            worker.submit(frame.copy(), idx, t)
            idx += 1

            now = time.monotonic()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                disp_fps = 0.9 * disp_fps + 0.1 * (1.0 / dt)

            snap = worker.snapshot()
            annotate.draw_rim(frame, rim)
            if snap["trail"]:
                annotate.draw_trajectory(frame, snap["trail"])
            if snap["ball"] is not None:
                annotate.draw_ball(frame, snap["ball"])
            if show_skel and snap["pose"] is not None:
                annotate.draw_pose(frame, snap["pose"])
            draw_last_shot_banner(frame, snap)
            if show_hud:
                draw_hud(frame, snap, rim.camera_view, snap["infer_fps"], disp_fps)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("s"):
                show_skel = not show_skel
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("r"):
                worker.tracker = LiveShotTracker(rim, fps)
                print("Session reset.")
            elif key == ord("c"):
                new_rim = calibrate_live(cap, win, mirror, args.camera_view)
                if new_rim is not None:
                    rim = new_rim
                    worker.rim = rim
                    worker.tracker = LiveShotTracker(rim, fps)
                    if args.calib:
                        detect.save_calibration(args.calib, rim)
                    print("Rim recalibrated; session reset.")
    finally:
        worker.stop()
        worker.join(timeout=2.0)
        tracker = worker.tracker
        worker.close()
        cap.release()
        cv2.destroyAllWindows()
        if tracker.shots:
            save_session(args.out_dir, tracker, rim, args.llm)
        else:
            print("No shots captured — nothing saved.")


if __name__ == "__main__":
    main()
