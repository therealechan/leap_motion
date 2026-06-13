#!/usr/bin/env python3
"""Real-time shot tracking.

`LiveShotTracker` ingests one frame's (ball, pose) at a time and decides *online*
when a shot starts and ends. The moment a shot ends it hands the buffered
sub-clip to the SAME `analysis.analyze()` used offline, so a shot measured live
gets identical metrics to the same shot measured from a recorded file — the live
path adds streaming bookkeeping, not a second copy of the math.

This module has no camera / OpenCV dependency, so it is unit-tested by feeding a
synthetic session through it frame by frame (see verify_shot_coach.py).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from . import analysis
from . import config as C
from .types import BallObs, PoseObs, RimModel, ShotMetrics, ShotWindow


class LiveShotTracker:
    """Streaming shot detector. Call `update(...)` every frame; it returns a
    finalized `ShotMetrics` on the frame a shot completes, else None.

    State machine on the ball's vertical motion (y is DOWN, so up = negative vy):
        idle  --(fast upward launch)-->  flight  --(lands / lost)-->  finalize
    """

    def __init__(self, rim: RimModel, fps: float,
                 pre_roll_s: float = 1.5, max_lost: int = 8,
                 history_s: float = 5.0, max_flight_s: float = 3.0):
        self.rim = rim
        self.fps = float(fps)
        self.ppf = analysis._ppf(rim)
        self.v_launch = 6.5 * self.ppf
        self.max_lost = int(max_lost)
        self.pre_roll = max(1, int(pre_roll_s * fps))
        self.max_flight = max(1, int(max_flight_s * fps))
        self._hist = max(self.pre_roll + self.max_flight + int(fps),
                         int(history_s * fps))

        self.ball_hist: Deque[BallObs] = deque()
        self.pose_hist: Dict[int, PoseObs] = {}
        self._present: set = set()           # frames with a ball detection
        self._cy: Deque[Tuple[float, float]] = deque(maxlen=5)  # (t, cy)

        self.state = "idle"
        self.release_frame: Optional[int] = None
        self.launch_cy: Optional[float] = None
        self.apex_cy: Optional[float] = None
        self.lost = 0
        self.flight_len = 0

        self.shots: List[ShotMetrics] = []
        self.windows: List[ShotWindow] = []
        self._next_id = 0

    # -- public -------------------------------------------------------------
    def update(self, frame_idx: int, t: float,
               ball: Optional[BallObs], pose: Optional[PoseObs]
               ) -> Optional[ShotMetrics]:
        if pose is not None:
            self.pose_hist[frame_idx] = pose
        if ball is not None:
            self.ball_hist.append(ball)
            self._present.add(ball.frame)
            self._cy.append((t, ball.cy))
            self.lost = 0
        else:
            self.lost += 1
        self._prune(frame_idx)

        vy = self._recent_vy()
        result = None

        if self.state == "idle":
            if ball is not None and vy is not None and vy < -self.v_launch:
                self.state = "flight"
                self.release_frame = frame_idx
                self.launch_cy = ball.cy
                self.apex_cy = ball.cy
                self.flight_len = 0
        elif self.state == "flight":
            self.flight_len += 1
            if ball is not None:
                self.apex_cy = min(self.apex_cy, ball.cy)
            if self._flight_ended(ball, vy):
                result = self._finalize(frame_idx)
                self._reset_flight()
        return result

    @property
    def in_flight(self) -> bool:
        return self.state == "flight"

    def active_trail(self, frame_idx: int, max_len: int = 60) -> List[BallObs]:
        """Recent ball positions for drawing the live trajectory."""
        lo = (self.release_frame if self.release_frame is not None
              else frame_idx - max_len)
        return [b for b in self.ball_hist if lo <= b.frame <= frame_idx][-max_len:]

    # -- internals ----------------------------------------------------------
    def _recent_vy(self) -> Optional[float]:
        if len(self._cy) < 2:
            return None
        ts = np.array([c[0] for c in self._cy], float)
        cys = np.array([c[1] for c in self._cy], float)
        if ts[-1] - ts[0] < 1e-6:
            return None
        # slope of cy vs t (px/s); a fit over the few recent samples de-noises it
        return float(np.polyfit(ts, cys, 1)[0])

    def _flight_ended(self, ball: Optional[BallObs], vy: Optional[float]) -> bool:
        if self.lost > self.max_lost:                 # ball gone -> shot over
            return True
        if self.flight_len > self.max_flight:         # safety cap
            return True
        if ball is not None and self.launch_cy is not None:
            past_apex = vy is not None and vy > 0
            descended = ball.cy > self.launch_cy + 0.2 * self.ppf
            if past_apex and descended:               # came back down past release
                return True
        return False

    def _reset_flight(self):
        self.state = "idle"
        self.release_frame = None
        self.launch_cy = None
        self.apex_cy = None
        self.lost = 0
        self.flight_len = 0

    def _gather_start(self, release_frame: int) -> int:
        """Walk back through contiguous ball frames before release (bounded)."""
        start = release_frame
        floor = release_frame - self.pre_roll
        while start - 1 >= floor and (start - 1) in self._present:
            start -= 1
        return start

    def _finalize(self, frame_idx: int) -> Optional[ShotMetrics]:
        if self.release_frame is None:
            return None
        start = self._gather_start(self.release_frame)
        balls = [b for b in self.ball_hist if start <= b.frame <= frame_idx]
        if len(balls) < 4:
            return None
        poses = [self.pose_hist[f] for f in range(start, frame_idx + 1)
                 if f in self.pose_hist]
        shots, windows = analysis.analyze(balls, poses, self.rim, self.fps)
        if not shots:
            return None
        # the shot whose release lines up with the one we tracked
        k = int(np.argmin([abs(w.release_frame - self.release_frame)
                           for w in windows]))
        shot, win = shots[k], windows[k]
        shot.shot_id = self._next_id
        win.shot_id = self._next_id
        self._next_id += 1
        self.shots.append(shot)
        self.windows.append(win)
        return shot

    def _prune(self, frame_idx: int):
        cutoff = frame_idx - self._hist
        if self.state == "flight" and self.release_frame is not None:
            cutoff = min(cutoff, self._gather_start(self.release_frame) - 1)
        while self.ball_hist and self.ball_hist[0].frame < cutoff:
            old = self.ball_hist.popleft()
            self._present.discard(old.frame)
        for f in [f for f in self.pose_hist if f < cutoff]:
            del self.pose_hist[f]


def replay(balls: List[BallObs], poses: List[PoseObs], rim: RimModel,
           fps: float) -> List[ShotMetrics]:
    """Feed a recorded session through the live tracker frame-by-frame.

    Used by the test harness to prove streaming == batch on the same data.
    """
    tracker = LiveShotTracker(rim, fps)
    bbf = {b.frame: b for b in balls}
    pbf = {p.frame: p for p in poses}
    last = max([b.frame for b in balls] + [p.frame for p in poses] + [0])
    for f in range(last + 1):
        tracker.update(f, f / fps, bbf.get(f), pbf.get(f))
    return tracker.shots
