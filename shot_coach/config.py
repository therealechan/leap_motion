#!/usr/bin/env python3
"""Constants, model paths, landmark indices and court geometry.

All other modules import their shared numbers from here so there is a single
source of truth (and so the synthetic generator and the metric code agree on
conventions).

Coordinate convention (used everywhere):
    image pixels, origin top-left, +x right, +y DOWN.
    "up" in the world is therefore -y; a ball going up has decreasing cy.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# --- model files (downloaded next to the scripts; see README) --------------
POSE_MODEL_PATH = os.path.join(ROOT, "pose_landmarker_full.task")
OBJECT_MODEL_PATH = os.path.join(ROOT, "efficientdet_lite2.tflite")
# lighter variants for the real-time `--fast` path (optional download)
POSE_LITE_PATH = os.path.join(ROOT, "pose_landmarker_lite.task")
OBJECT_LITE_PATH = os.path.join(ROOT, "efficientdet_lite0.tflite")

# ===========================================================================
# MediaPipe Pose (BlazePose GHUM) — 33 landmark indices
# ===========================================================================
NOSE = 0
LEFT_EYE_INNER, LEFT_EYE, LEFT_EYE_OUTER = 1, 2, 3
RIGHT_EYE_INNER, RIGHT_EYE, RIGHT_EYE_OUTER = 4, 5, 6
LEFT_EAR, RIGHT_EAR = 7, 8
MOUTH_LEFT, MOUTH_RIGHT = 9, 10
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_PINKY, RIGHT_PINKY = 17, 18
LEFT_INDEX, RIGHT_INDEX = 19, 20
LEFT_THUMB, RIGHT_THUMB = 21, 22
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32

N_POSE_LANDMARKS = 33

# Handy symmetric groupings keyed by side ("L"/"R").
SHOULDER = {"L": LEFT_SHOULDER, "R": RIGHT_SHOULDER}
ELBOW = {"L": LEFT_ELBOW, "R": RIGHT_ELBOW}
WRIST = {"L": LEFT_WRIST, "R": RIGHT_WRIST}
INDEX = {"L": LEFT_INDEX, "R": RIGHT_INDEX}
HIP = {"L": LEFT_HIP, "R": RIGHT_HIP}
KNEE = {"L": LEFT_KNEE, "R": RIGHT_KNEE}
ANKLE = {"L": LEFT_ANKLE, "R": RIGHT_ANKLE}
HEEL = {"L": LEFT_HEEL, "R": RIGHT_HEEL}
FOOT_INDEX = {"L": LEFT_FOOT_INDEX, "R": RIGHT_FOOT_INDEX}

# Connections for drawing the skeleton overlay.
POSE_CONNECTIONS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL), (LEFT_HEEL, LEFT_FOOT_INDEX),
    (RIGHT_ANKLE, RIGHT_HEEL), (RIGHT_HEEL, RIGHT_FOOT_INDEX),
    (NOSE, LEFT_SHOULDER), (NOSE, RIGHT_SHOULDER),
]

# ===========================================================================
# Real-world dimensions (feet) — used for px<->ft scaling when calibrated
# ===========================================================================
RIM_DIAMETER_FT = 1.5            # regulation hoop = 18 in
RIM_HEIGHT_FT = 10.0
BALL_DIAMETER_FT = 0.7875        # men's ball ~9.45 in (29.5 in circumference)
BACKBOARD_TO_RIM_CENTER_FT = 1.25
FREE_THROW_DIST_FT = 13.75       # rim center -> FT line (15 ft from backboard)
THREE_PT_TOP_FT = 23.75
THREE_PT_CORNER_FT = 22.0

# ===========================================================================
# Court zones — classified from estimated distance (ft) + horizontal position.
# Distance is only meaningful when the rim calibration supplies px_per_ft;
# otherwise zone falls back to "unknown".
# ===========================================================================
# (max_distance_ft, zone_name) checked in order.
ZONE_BY_DISTANCE = [
    (4.0, "paint"),
    (10.0, "short_mid"),
    (16.0, "mid_range"),
    (22.5, "wing_or_corner_3"),   # refined to corner/wing by lateral offset
    (1e9, "deep_3"),
]
FREE_THROW_TOLERANCE_FT = 1.5    # |dist - FT line| within this -> "free_throw"

# ===========================================================================
# Detection / tracking thresholds
# ===========================================================================
SPORTS_BALL_LABELS = ("sports ball", "sports_ball")
DEFAULT_BALL_SCORE = 0.30        # ObjectDetector min score for the ball
DEFAULT_MAX_TRACK_GAP = 6        # frames a ball track may be interpolated over

# ===========================================================================
# Shot segmentation / outcome thresholds (all scale-invariant where possible)
# ===========================================================================
# A "make" if the descending ball center passes within this fraction of the
# rim radius of the rim center, in the rim plane.
MAKE_RADIUS_FRACTION = 0.85
# Camera view determines what a horizontal miss means:
#   "front"    (camera behind/in front of shooter, facing the rim) -> left/right
#   "side"     (camera on the baseline/sideline)                   -> short/long
DEFAULT_CAMERA_VIEW = "front"

# ===========================================================================
# Coaching feedback (optional LLM layer)
# ===========================================================================
# Default model for the optional Anthropic coaching pass. Overridable via the
# SHOT_COACH_MODEL env var or the CLI. The rules engine runs with no API.
DEFAULT_LLM_MODEL = os.environ.get("SHOT_COACH_MODEL", "claude-opus-4-8")


def have_pose_model() -> bool:
    return os.path.exists(POSE_MODEL_PATH)


def have_object_model() -> bool:
    return os.path.exists(OBJECT_MODEL_PATH)
