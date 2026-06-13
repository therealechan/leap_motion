"""shot_coach — AI basketball shooting coach.

Analyzes practice video of jump shots / free throws and produces per-shot
metrics, an annotated video, a session summary, and plain-language coaching
feedback.

Computer-vision stack (kept consistent with the rest of this repo):
  * MediaPipe Tasks `PoseLandmarker`  -> shooter body pose (33 joints)
  * MediaPipe Tasks `ObjectDetector`  -> ball (COCO "sports ball") + a classical
    HSV / Hough fallback for the small, fast, motion-blurred ball
  * the rim is a *static* object on a fixed camera, so it is handled by a
    one-time calibration (manual or auto) rather than per-frame detection.

The pipeline is deliberately split so the numeric core (`geom`, `analysis`)
can be exercised end-to-end on synthetic data with no camera and no real
footage -- see `verify_shot_coach.py`.
"""

from . import config, types, geom  # noqa: F401

__all__ = ["config", "types", "geom"]
