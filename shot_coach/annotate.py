#!/usr/bin/env python3
"""Annotated video + session-summary plots for the shot-analysis pipeline.

Two jobs, both pure presentation (they consume the frozen types; they never
compute mechanics):

  1. Overlay drawing on BGR frames -- skeleton, ball, rim, trajectory trail and
     a translucent metrics panel -- plus a one-call `annotate_video` that burns
     those overlays into an output .mp4.
  2. `summary_plots`, a headless (Agg) matplotlib pass that writes a small set of
     session PNGs: shot-location chart, metric distributions, and a feature /
     make-miss correlation chart.

Drawing style is kept consistent with hand_fire.py / lip_tracker.py: OpenCV on a
uint8 BGR image, cv2.LINE_AA everywhere, a dark translucent HUD panel like
`hand_fire.draw_hud`. All geometry is scale-tolerant: nothing here assumes a
particular frame size, and every helper works on a blank `np.zeros((H,W,3))`
frame so the overlay code is unit-testable with no real video.

Coordinate convention (shared with the rest of the package): image pixels,
origin top-left, +x right, +y DOWN; "up" is -y.
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from . import config as C, types as T, geom  # noqa: F401  (geom kept for parity)


# ===========================================================================
# Colors (BGR) -- one palette so the video and the legend agree.
# ===========================================================================
COL_SKELETON = (90, 220, 120)     # green limbs (matches hand_fire skeleton)
COL_JOINT = (0, 255, 0)
COL_SHOOTING = (40, 140, 255)     # orange: shooting-side arm highlight
COL_BALL = (0, 215, 255)          # amber ball
COL_BALL_BOX = (90, 230, 255)
COL_RIM = (60, 200, 255)          # cyan-orange rim
COL_BACKBOARD = (200, 200, 200)
COL_TRAJ = (255, 200, 60)         # light-blue trail
COL_MAKE = (90, 220, 90)          # green
COL_MISS = (60, 60, 235)          # red
COL_TEXT = (235, 235, 235)
COL_PANEL_EDGE = (120, 120, 120)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Pose landmarks we mark as dots (the ones the skeleton connects).
_POSE_POINTS = sorted({i for a, b in C.POSE_CONNECTIONS for i in (a, b)})
# Shooting-arm connections per handedness, drawn in the highlight color.
_SHOOTING_ARM = {
    "R": {(C.RIGHT_SHOULDER, C.RIGHT_ELBOW), (C.RIGHT_ELBOW, C.RIGHT_WRIST)},
    "L": {(C.LEFT_SHOULDER, C.LEFT_ELBOW), (C.LEFT_ELBOW, C.LEFT_WRIST)},
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _ipt(p) -> tuple:
    """A point -> integer (x, y) tuple, NaN-safe (NaN collapses to 0)."""
    x, y = float(p[0]), float(p[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return (int(round(x)), int(round(y)))


def _fmt(v, suffix="", nan="--") -> str:
    """Format a possibly-None / NaN float for the HUD."""
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return nan
        return f"{float(v):.1f}{suffix}"
    except (TypeError, ValueError):
        return nan


def _panel(frame, x0, y0, w, h, alpha=0.55):
    """Dark translucent rectangle (like hand_fire.draw_hud), clipped to frame."""
    H, W = frame.shape[:2]
    x0 = max(0, min(int(x0), W - 1))
    y0 = max(0, min(int(y0), H - 1))
    x1 = max(0, min(int(x0 + w), W))
    y1 = max(0, min(int(y0 + h), H))
    if x1 <= x0 or y1 <= y0:
        return
    sub = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(sub), alpha, sub, 1.0 - alpha, 0, sub)
    frame[y0:y1, x0:x1] = sub
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), COL_PANEL_EDGE, 1)


# ===========================================================================
# Per-element drawing (mutate `frame` in place)
# ===========================================================================
def draw_rim(frame, rim: T.RimModel) -> None:
    """Draw the rim opening (box), its center marker, and the backboard rect."""
    if rim is None:
        return
    # Backboard (if calibration gave us one).
    if rim.backboard is not None:
        bx, by, bw, bh = rim.backboard
        p0, p1 = _ipt((bx, by)), _ipt((bx + bw, by + bh))
        if p0 and p1:
            cv2.rectangle(frame, p0, p1, COL_BACKBOARD, 1, cv2.LINE_AA)

    cx, cy, r = rim.cx, rim.cy, max(1.0, rim.radius)
    # The rim opening as a flat box straddling the rim plane y = cy.
    th = max(3.0, r * 0.5)
    p0, p1 = _ipt((cx - r, cy - th)), _ipt((cx + r, cy + th))
    if p0 and p1:
        cv2.rectangle(frame, p0, p1, COL_RIM, 2, cv2.LINE_AA)
    # Rim plane line + center marker.
    pl, pr = _ipt((rim.left, cy)), _ipt((rim.right, cy))
    if pl and pr:
        cv2.line(frame, pl, pr, COL_RIM, 2, cv2.LINE_AA)
    ctr = _ipt((cx, cy))
    if ctr:
        cv2.drawMarker(frame, ctr, COL_RIM, cv2.MARKER_CROSS,
                       max(8, int(r)), 2, cv2.LINE_AA)
    lbl = _ipt((cx - r, cy - th - 6))
    if lbl:
        cv2.putText(frame, "RIM", lbl, FONT, 0.5, COL_RIM, 1, cv2.LINE_AA)


def draw_pose(frame, pose: T.PoseObs) -> None:
    """Draw the skeleton from C.POSE_CONNECTIONS, highlighting the shooting arm."""
    if pose is None:
        return
    lm = np.asarray(pose.lm, np.float32)
    vis = np.asarray(pose.vis, np.float32)
    if lm.ndim != 2 or lm.shape[0] < C.N_POSE_LANDMARKS:
        return

    # Decide which side is "shooting" purely for the highlight: prefer the side
    # whose wrist is higher (smaller y). Cosmetic only -- never load-bearing.
    hand = "R"
    try:
        if (vis[C.LEFT_WRIST] > 0.3 and
                lm[C.LEFT_WRIST, 1] < lm[C.RIGHT_WRIST, 1] - 1e-6):
            hand = "L"
    except (IndexError, ValueError):
        pass
    shooting = _SHOOTING_ARM.get(hand, set())

    for a, b in C.POSE_CONNECTIONS:
        if vis[a] < 0.3 or vis[b] < 0.3:
            continue
        pa, pb = _ipt(lm[a]), _ipt(lm[b])
        if not (pa and pb):
            continue
        if (a, b) in shooting or (b, a) in shooting:
            cv2.line(frame, pa, pb, COL_SHOOTING, 3, cv2.LINE_AA)
        else:
            cv2.line(frame, pa, pb, COL_SKELETON, 2, cv2.LINE_AA)

    for i in _POSE_POINTS:
        if vis[i] < 0.3:
            continue
        p = _ipt(lm[i])
        if p:
            cv2.circle(frame, p, 3, COL_JOINT, -1, cv2.LINE_AA)


def draw_ball(frame, ball: T.BallObs) -> None:
    """Draw the ball as a circle + bounding box at its detected radius."""
    if ball is None:
        return
    c = _ipt((ball.cx, ball.cy))
    if not c:
        return
    r = ball.r
    if not (isinstance(r, (int, float)) and np.isfinite(r) and r > 0):
        r = 10.0
    r = int(round(r))
    cv2.circle(frame, c, r, COL_BALL, 2, cv2.LINE_AA)
    cv2.circle(frame, c, 2, COL_BALL, -1, cv2.LINE_AA)
    p0, p1 = _ipt((ball.cx - r, ball.cy - r)), _ipt((ball.cx + r, ball.cy + r))
    if p0 and p1:
        cv2.rectangle(frame, p0, p1, COL_BALL_BOX, 1, cv2.LINE_AA)


def draw_trajectory(frame, balls: "list[T.BallObs]") -> None:
    """Polyline through ball centers (oldest -> newest) with a dot per sample.

    Older points are dimmer so the trail reads as motion. Tolerates an empty
    or single-element list."""
    if not balls:
        return
    pts = []
    for b in balls:
        p = _ipt((b.cx, b.cy))
        if p:
            pts.append(p)
    if not pts:
        return
    n = len(pts)
    for i in range(1, n):
        f = i / max(1, n - 1)               # 0 (old) .. 1 (new)
        col = tuple(int(c * (0.35 + 0.65 * f)) for c in COL_TRAJ)
        cv2.line(frame, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        f = i / max(1, n - 1)
        rad = 2 if i < n - 1 else 4
        col = tuple(int(c * (0.35 + 0.65 * f)) for c in COL_TRAJ)
        cv2.circle(frame, p, rad, col, -1, cv2.LINE_AA)


# ===========================================================================
# Active-shot lookup + the metrics panel
# ===========================================================================
def _active_window(frame_idx: int, windows: "list[T.ShotWindow]"):
    """Return the ShotWindow whose [start_frame, end_frame] contains frame_idx."""
    if not windows:
        return None
    for w in windows:
        if w.start_frame <= frame_idx <= w.end_frame:
            return w
    return None


def _shot_for_window(win, shots: "list[T.ShotMetrics]"):
    if win is None or not shots:
        return None
    for s in shots:
        if s.shot_id == win.shot_id:
            return s
    return None


def _phase_label(frame_idx: int, win) -> str:
    """Human label for where in the shot we are (cosmetic)."""
    if win is None:
        return ""
    if frame_idx < win.release_frame:
        return "GATHER"
    if frame_idx < win.apex_frame:
        return "RELEASE"
    if frame_idx < win.rim_frame:
        return "FLIGHT"
    return "RESULT"


def _draw_metrics_panel(frame, win, shot) -> None:
    """Translucent panel for the active shot: outcome + key release numbers."""
    if win is None:
        return
    x0, y0, pw, ph = 12, 12, 280, 196
    _panel(frame, x0, y0, pw, ph)

    cv2.putText(frame, f"SHOT #{win.shot_id}", (x0 + 12, y0 + 26),
                FONT, 0.6, (80, 180, 255), 2, cv2.LINE_AA)

    if shot is None:
        cv2.putText(frame, "(metrics pending)", (x0 + 12, y0 + 52),
                    FONT, 0.5, COL_TEXT, 1, cv2.LINE_AA)
        return

    o, r = shot.outcome, shot.release
    res = "MAKE" if o.make else f"MISS ({o.miss_type})"
    rcol = COL_MAKE if o.make else COL_MISS
    cv2.putText(frame, res, (x0 + 12, y0 + 52),
                FONT, 0.6, rcol, 2, cv2.LINE_AA)

    rows = [
        ("Release angle", _fmt(r.release_angle_deg, " deg")),
        ("Time to release", _fmt(r.time_to_release, " s")),
        ("Release height", _fmt(r.release_height_ratio)),
        ("Entry angle", _fmt(r.entry_angle_deg, " deg")),
        ("Zone", str(shot.zone)),
    ]
    y = y0 + 78
    for label, val in rows:
        cv2.putText(frame, f"{label}:", (x0 + 12, y),
                    FONT, 0.46, COL_TEXT, 1, cv2.LINE_AA)
        cv2.putText(frame, val, (x0 + 170, y),
                    FONT, 0.46, (90, 230, 255), 1, cv2.LINE_AA)
        y += 22


# ===========================================================================
# Full-frame overlay (returns a copy -- the only non-mutating composite)
# ===========================================================================
def render_overlay(frame, frame_idx: int, balls_by_frame: dict, poses_by_frame: dict,
                   rim: T.RimModel, windows: "list[T.ShotWindow]", shots: "list[T.ShotMetrics]",
                   trail_len: int = 40) -> "np.ndarray":
    """Compose all overlays for one frame and return a NEW frame.

    Draws (in z-order): rim, the trajectory trail for the active shot window,
    the current pose, the current ball, and -- when frame_idx falls inside a
    shot window -- a metrics panel for that shot. `balls_by_frame` /
    `poses_by_frame` are dicts keyed by frame index. Works on any blank frame.
    """
    out = frame.copy()

    draw_rim(out, rim)

    win = _active_window(frame_idx, windows)

    # Trajectory trail: the last `trail_len` ball positions up to frame_idx that
    # belong to the active shot window (so trails don't bleed across attempts).
    if win is not None and balls_by_frame:
        lo = max(win.start_frame, frame_idx - trail_len + 1)
        trail = [balls_by_frame[f] for f in range(lo, frame_idx + 1)
                 if f in balls_by_frame and balls_by_frame[f] is not None]
        draw_trajectory(out, trail)

    pose = poses_by_frame.get(frame_idx) if poses_by_frame else None
    draw_pose(out, pose)

    ball = balls_by_frame.get(frame_idx) if balls_by_frame else None
    draw_ball(out, ball)

    if win is not None:
        shot = _shot_for_window(win, shots)
        _draw_metrics_panel(out, win, shot)
        phase = _phase_label(frame_idx, win)
        if phase:
            cv2.putText(out, phase, (out.shape[1] - 150, 30),
                        FONT, 0.6, (180, 255, 180), 2, cv2.LINE_AA)

    return out


# ===========================================================================
# Video writer
# ===========================================================================
def _index_by_frame(items) -> dict:
    """Map .frame -> obs (last write wins on a duplicate frame index)."""
    out = {}
    for it in items or []:
        try:
            out[int(it.frame)] = it
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def annotate_video(video_path: str, out_path: str, balls: "list[T.BallObs]",
                   poses: "list[T.PoseObs]", rim: T.RimModel,
                   windows: "list[T.ShotWindow]", shots: "list[T.ShotMetrics]") -> str:
    """Read `video_path`, burn overlays onto every frame, write to `out_path`.

    Returns `out_path`. Raises FileNotFoundError if the input cannot be opened.
    Transient frame-read failures are tolerated like hand_fire's capture loop.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not (fps and fps > 1e-3):
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    balls_by_frame = _index_by_frame(balls)
    poses_by_frame = _index_by_frame(poses)

    frame_idx = 0
    read_fails = 0
    last_good = None
    RETRY_BUDGET = 5            # tolerate a few mid-stream decode hiccups, not EOF
    try:
        while True:
            if total and frame_idx >= total:   # reached the known end -> stop cleanly
                break
            ok, frame = cap.read()
            if not ok:
                # True EOF (we've consumed the known frames, or no last frame to
                # reuse) vs a transient mid-stream hiccup. Without this guard a
                # final failed read would be retried up to the budget, appending
                # duplicate frames to the end of every output.
                read_fails += 1
                if (last_good is None or read_fails > RETRY_BUDGET
                        or (total and frame_idx >= total - 1)):
                    break
                frame = last_good.copy()       # reuse last good frame for a blip
            else:
                read_fails = 0
                last_good = frame
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h))
            out = render_overlay(frame, frame_idx, balls_by_frame, poses_by_frame,
                                 rim, windows, shots)
            writer.write(out)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return out_path


# ===========================================================================
# Session summary plots (matplotlib, headless)
# ===========================================================================
# Features we report distributions / correlations for, with display labels.
_DIST_FEATURES = [
    ("release_angle_deg", "Release angle (deg)"),
    ("time_to_release_s", "Time to release (s)"),
    ("release_height_ratio", "Release height ratio"),
]


def _setup_mpl():
    """Import matplotlib with the Agg backend set BEFORE pyplot. Returns plt."""
    import matplotlib
    matplotlib.use("Agg")          # headless: must precede pyplot import
    import matplotlib.pyplot as plt
    return plt


def _rows(shots):
    """Flatten shots to to_row() dicts, skipping anything malformed."""
    out = []
    for s in shots or []:
        try:
            out.append(s.to_row())
        except Exception:          # a half-built ShotMetrics shouldn't kill the plot
            continue
    return out


def _vals(rows, key):
    """Finite float values for `key` across rows."""
    out = []
    for r in rows:
        v = r.get(key)
        try:
            f = float(v)
            if np.isfinite(f):
                out.append(f)
        except (TypeError, ValueError):
            continue
    return out


def _placeholder(ax, msg="no shots"):
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            transform=ax.transAxes, fontsize=11, color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])


def summary_plots(summary: dict, shots: "list[T.ShotMetrics]", rim: "T.RimModel|None",
                  out_dir: str, prefix: str = "session") -> "list[str]":
    """Write >=3 session PNGs to `out_dir`; return the list of paths written.

    Files:
      <prefix>_locations.png      shot release/crossing positions vs the rim,
                                  colored make (green) / miss (red).
      <prefix>_distributions.png  histograms of release angle, time-to-release
                                  and release-height ratio.
      <prefix>_correlations.png   bar chart of summary['correlations'] r-values
                                  plus a make/miss tally.

    Runs headless (Agg) and handles empty / tiny sessions by writing valid
    placeholder figures instead of crashing.
    """
    plt = _setup_mpl()
    os.makedirs(out_dir, exist_ok=True)
    summary = summary or {}
    rows = _rows(shots)
    paths: "list[str]" = []

    # px<->ft scaling (if calibrated we can label location axes in feet).
    ppf = getattr(rim, "px_per_ft", None) if rim is not None else None
    use_ft = bool(ppf and np.isfinite(ppf) and ppf > 1e-6)
    unit = "ft" if use_ft else "px"

    # -- make/miss tally: prefer the summary's counts, else derive from shots --
    n_make = summary.get("n_makes", summary.get("makes"))
    n_miss = summary.get("n_misses", summary.get("misses"))
    if n_make is None or n_miss is None:
        makes = sum(1 for r in rows if r.get("make"))
        n_make, n_miss = makes, len(rows) - makes
    n_make, n_miss = int(n_make or 0), int(n_miss or 0)
    total = n_make + n_miss
    make_rate = (n_make / total) if total else 0.0

    # =====================================================================
    # 1) shot locations relative to the rim
    # =====================================================================
    p_loc = os.path.join(out_dir, f"{prefix}_locations.png")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    plotted = 0
    for r in rows:
        off = r.get("cross_offset_px")           # signed px right of rim center
        dist_ft = r.get("distance_ft")
        if off is None:
            continue
        try:
            x = float(off)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(x):
            continue
        if use_ft:
            x = x / ppf
        # y axis: shot distance from the rim (down the chart = farther away).
        try:
            y = float(dist_ft) if dist_ft is not None else np.nan
        except (TypeError, ValueError):
            y = np.nan
        if not np.isfinite(y):
            # No distance estimate: stack shots just below the rim by index.
            y = 1.0 + 0.4 * plotted
        col = "#2ecc71" if r.get("make") else "#e74c3c"
        ax.scatter([x], [y], c=col, s=80, edgecolors="k",
                   linewidths=0.5, zorder=3)
        ax.annotate(str(r.get("shot_id", "")), (x, y), fontsize=7,
                    ha="center", va="center", color="k", zorder=4)
        plotted += 1

    # Rim marker at the origin (rim center, 0 distance).
    ax.scatter([0], [0], marker="s", s=160, c="#34495e",
               edgecolors="k", zorder=5, label="rim")
    ax.axvline(0, color="0.7", lw=1, ls="--", zorder=1)
    if use_ft:
        # rim opening width, in feet, as a guide band.
        half = C.RIM_DIAMETER_FT / 2.0
        ax.axvspan(-half, half, color="0.85", zorder=0)
    ax.invert_yaxis()              # farther shots lower on the chart
    ax.set_xlabel(f"horizontal offset from rim center ({unit})  (+ = right)")
    ax.set_ylabel(f"distance from rim ({'ft' if use_ft or any(_vals(rows,'distance_ft')) else 'rank'})")
    title = f"Shot locations  -  {n_make}/{total} made"
    ax.set_title(title)
    # Legend proxies for make / miss.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71",
               markeredgecolor="k", markersize=9, label="make"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c",
               markeredgecolor="k", markersize=9, label="miss"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#34495e",
               markeredgecolor="k", markersize=10, label="rim"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    if plotted == 0:
        _placeholder(ax, "no shot locations")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(p_loc, dpi=110)
    plt.close(fig)
    paths.append(p_loc)

    # =====================================================================
    # 2) metric distributions (histograms)
    # =====================================================================
    p_dist = os.path.join(out_dir, f"{prefix}_distributions.png")
    fig, axes = plt.subplots(1, len(_DIST_FEATURES), figsize=(12.0, 4.0))
    if len(_DIST_FEATURES) == 1:
        axes = [axes]
    for ax, (key, label) in zip(axes, _DIST_FEATURES):
        vals = _vals(rows, key)
        if len(vals) >= 1:
            bins = max(4, min(15, len(vals)))
            ax.hist(vals, bins=bins, color="#3498db",
                    edgecolor="white", alpha=0.9)
            mean = float(np.mean(vals))
            ax.axvline(mean, color="#e67e22", lw=2,
                       label=f"mean {mean:.2f}")
            ax.legend(fontsize=8)
        else:
            _placeholder(ax)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.2)
    fig.suptitle(f"Release metric distributions  (n={len(rows)})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(p_dist, dpi=110)
    plt.close(fig)
    paths.append(p_dist)

    # =====================================================================
    # 3) correlations + make/miss summary
    # =====================================================================
    p_corr = os.path.join(out_dir, f"{prefix}_correlations.png")
    corr = summary.get("correlations") or {}
    # session.aggregate stores each correlation as a {"r","n"} dict; unwrap it
    # (a bare scalar is tolerated too). Keep finite r-values; sort by magnitude.
    items = []
    for k, v in (corr.items() if isinstance(corr, dict) else []):
        r = v.get("r") if isinstance(v, dict) else v
        try:
            f = float(r)
            if np.isfinite(f):
                items.append((str(k), f))
        except (TypeError, ValueError):
            continue
    items.sort(key=lambda kv: abs(kv[1]), reverse=True)

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.0, 5.0),
        gridspec_kw={"width_ratios": [3, 1]})

    if items:
        names = [k for k, _ in items]
        rvals = [v for _, v in items]
        ypos = np.arange(len(names))
        colors = ["#e74c3c" if v >= 0 else "#3498db" for v in rvals]
        axL.barh(ypos, rvals, color=colors, edgecolor="k", linewidth=0.4)
        axL.set_yticks(ypos)
        axL.set_yticklabels(names, fontsize=9)
        axL.invert_yaxis()
        axL.axvline(0, color="0.4", lw=1)
        axL.set_xlim(-1.05, 1.05)
        axL.set_xlabel("Pearson r  (miss  vs  feature)")
        axL.set_title("Feature / miss correlation")
        for y, v in zip(ypos, rvals):
            axL.text(v + (0.02 if v >= 0 else -0.02), y, f"{v:+.2f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=8)
    else:
        _placeholder(axL, "no correlations")
        axL.set_title("Feature / miss correlation")

    # Right: make/miss bar tally.
    axR.bar(["make", "miss"], [n_make, n_miss],
            color=["#2ecc71", "#e74c3c"], edgecolor="k")
    axR.set_title(f"Make / miss\n{make_rate*100:.0f}% on {total} shots")
    axR.set_ylabel("shots")
    top = max(1, n_make, n_miss)
    axR.set_ylim(0, top * 1.25)
    for i, n in enumerate((n_make, n_miss)):
        axR.text(i, n + top * 0.03, str(n), ha="center", fontsize=10)

    fig.suptitle("Session correlations", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(p_corr, dpi=110)
    plt.close(fig)
    paths.append(p_corr)

    return paths
