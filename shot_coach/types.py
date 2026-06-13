#!/usr/bin/env python3
"""Shared data types for the shot-analysis pipeline.

These dataclasses are the contract between modules. `ShotMetrics.to_row()`
defines the per-shot CSV/JSON schema; keep it stable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import numpy as np


# ===========================================================================
# Per-frame observations
# ===========================================================================
@dataclass
class BallObs:
    """A single ball detection in one frame (pixel coords)."""
    frame: int
    t: float                 # seconds from start of clip
    cx: float
    cy: float
    r: float                 # radius in px (NaN if unknown)
    score: float = 1.0
    source: str = "detector"  # "detector" | "color" | "interp" | "synthetic"

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.cx, self.cy], np.float32)


@dataclass
class PoseObs:
    """Shooter pose in one frame: 33 landmarks in pixel coords + visibility."""
    frame: int
    t: float
    lm: np.ndarray           # (33, 2) float32, pixel coords
    vis: np.ndarray          # (33,) float32 visibility in [0, 1]

    def pt(self, idx: int) -> np.ndarray:
        return self.lm[idx]


# ===========================================================================
# Static scene model (from calibration)
# ===========================================================================
@dataclass
class RimModel:
    """Rim geometry in image space. The rim "plane" is the horizontal line
    y = cy; a make is a descending crossing near cx within the rim opening."""
    cx: float
    cy: float
    width: float                                   # rim opening diameter (px)
    backboard: Optional[Tuple[float, float, float, float]] = None  # x,y,w,h
    px_per_ft: Optional[float] = None              # set when calibrated
    camera_view: str = "front"                     # "front" | "side"
    source: str = "manual"                         # "manual" | "auto" | "synthetic"

    @property
    def radius(self) -> float:
        return self.width / 2.0

    @property
    def left(self) -> float:
        return self.cx - self.radius

    @property
    def right(self) -> float:
        return self.cx + self.radius

    @property
    def center(self) -> np.ndarray:
        return np.array([self.cx, self.cy], np.float32)


# ===========================================================================
# Computed per-shot metrics
# ===========================================================================
@dataclass
class Outcome:
    make: bool
    miss_type: str            # "make"|"short"|"long"|"left"|"right"|"airball"|"unknown"
    cross_x: float            # x where descending ball met the rim plane (NaN if none)
    cross_offset_px: float    # signed cross_x - rim.cx (+ = right of center)
    cross_offset_rim: float   # offset in rim-radius units (1.0 = at the rim edge)
    confidence: float = 0.5


@dataclass
class ReleaseMetrics:
    t_release: float
    time_to_release: float            # s, gather/catch -> release
    release_cx: float
    release_cy: float
    release_height_px: float          # release height above the floor
    standing_height_px: float         # ankle->head when set
    release_height_ratio: float       # release_height / standing_height
    release_angle_deg: float          # launch angle above horizontal
    release_speed_px_s: float
    release_speed_ft_s: Optional[float]
    apex_cy: Optional[float]          # min cy reached (peak of arc)
    apex_height_px: Optional[float]   # apex height above floor
    entry_angle_deg: Optional[float]  # angle into the rim (below horizontal)


@dataclass
class BodyMetrics:
    """Single-camera approximations. Angles in degrees; ratios are
    normalized by shoulder width so they are scale invariant."""
    foot_symmetry: float          # |Lankle.x - rim_aligned| ... stance imbalance, px-normalized
    base_width_ratio: float       # ankle separation / shoulder width
    lateral_lean_deg: float       # shoulder-line tilt; + = leaning toward shooting side
    forward_lean_deg: float       # torso vs vertical (noisy in 2D); + = forward
    elbow_flare_deg: float        # shooting elbow deviation from the shoulder-wrist vertical plane
    guide_hand_sep: float         # off-hand wrist separation from ball at release / shoulder width
    followthrough_hold_s: float   # time the wrist stayed snapped after release
    wrist_snap_deg: float         # wrist flexion at follow-through


@dataclass
class ShotMetrics:
    shot_id: int
    handedness: str                    # "L" | "R"
    zone: str
    distance_ft: Optional[float]
    outcome: Outcome
    release: ReleaseMetrics
    body: BodyMetrics
    confidence: float = 0.5
    notes: str = ""

    # ---- flat CSV/JSON row -------------------------------------------------
    def to_row(self) -> dict:
        o, r, b = self.outcome, self.release, self.body

        def rnd(v, n=2):
            if v is None:
                return None
            try:
                if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                    return None
                return round(float(v), n)
            except (TypeError, ValueError):
                return v

        return {
            "shot_id": self.shot_id,
            "t_release_s": rnd(r.t_release),
            "handedness": self.handedness,
            "zone": self.zone,
            "distance_ft": rnd(self.distance_ft, 1),
            # outcome
            "make": bool(o.make),
            "miss_type": o.miss_type,
            "cross_offset_px": rnd(o.cross_offset_px),
            "cross_offset_rim": rnd(o.cross_offset_rim),
            # release
            "time_to_release_s": rnd(r.time_to_release),
            "release_height_ratio": rnd(r.release_height_ratio),
            "release_angle_deg": rnd(r.release_angle_deg, 1),
            "release_speed_ft_s": rnd(r.release_speed_ft_s, 1),
            "entry_angle_deg": rnd(r.entry_angle_deg, 1),
            # body
            "base_width_ratio": rnd(b.base_width_ratio),
            "lateral_lean_deg": rnd(b.lateral_lean_deg, 1),
            "forward_lean_deg": rnd(b.forward_lean_deg, 1),
            "elbow_flare_deg": rnd(b.elbow_flare_deg, 1),
            "guide_hand_sep": rnd(b.guide_hand_sep),
            "followthrough_hold_s": rnd(b.followthrough_hold_s),
            "wrist_snap_deg": rnd(b.wrist_snap_deg, 1),
            "confidence": rnd(self.confidence),
            "notes": self.notes,
        }


# Canonical column order for the CSV (also the JSON key order).
CSV_COLUMNS = [
    "shot_id", "t_release_s", "handedness", "zone", "distance_ft",
    "make", "miss_type", "cross_offset_px", "cross_offset_rim",
    "time_to_release_s", "release_height_ratio", "release_angle_deg",
    "release_speed_ft_s", "entry_angle_deg",
    "base_width_ratio", "lateral_lean_deg", "forward_lean_deg",
    "elbow_flare_deg", "guide_hand_sep", "followthrough_hold_s",
    "wrist_snap_deg", "confidence", "notes",
]


@dataclass
class ShotWindow:
    """Frame indices delimiting a single shot attempt."""
    shot_id: int
    start_frame: int     # gather / catch
    release_frame: int
    apex_frame: int
    rim_frame: int       # frame the ball reached the rim plane
    end_frame: int
    handedness: str = "R"
