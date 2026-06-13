#!/usr/bin/env python3
"""Shooter pose estimation — a thin wrapper over MediaPipe Tasks PoseLandmarker.

Mirrors the house style of ``hand_fire.py`` / ``lip_tracker.py``: it builds a
vision landmarker via the Tasks API (``mp.solutions`` is *not* available in this
build), runs it per frame, and converts the first detected pose's 33 normalized
BlazePose GHUM landmarks into pixel coordinates for the rest of the pipeline.

The model produces *normalized* coordinates (x, y in [0, 1]); we scale them by
the frame size to get pixels, keeping the project convention: origin top-left,
+x right, +y DOWN. No drawing happens here — ``annotate.py`` owns overlays.

Two running modes:
    "video"  -> ``detect_for_video`` with a strictly-increasing ms timestamp
                (the Tasks API crashes on a non-increasing timestamp, exactly
                like the hand/face trackers, so we track and bump ``last_ts``).
    "image"  -> ``detect`` (stateless single-image inference).

Usage:
    est = PoseEstimator()
    obs = est.detect(frame_bgr, frame_idx, t_seconds)   # -> T.PoseObs | None
    ...
    est.close()
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import config as C, types as T


class PoseEstimator:
    """Detect a single shooter pose per frame with MediaPipe PoseLandmarker.

    Wraps ``vision.PoseLandmarker`` (model ``C.POSE_MODEL_PATH``) the same way
    ``hand_fire.build_landmarker`` wraps the HandLandmarker: BaseOptions pointing
    at the .task file, ``RunningMode.VIDEO`` or ``IMAGE``, ``num_poses=1``.
    """

    def __init__(self, model_path=C.POSE_MODEL_PATH, running_mode="video",
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        # Robust to a missing model file: raise a clear error (the live demos
        # call sys.exit; a library should raise so callers can handle it).
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Pose model not found: {model_path}\n"
                "Download pose_landmarker_full.task (see README.md) and place "
                "it next to the scripts."
            )

        mode = str(running_mode).lower()
        if mode not in ("video", "image"):
            raise ValueError(
                f"running_mode must be 'video' or 'image', got {running_mode!r}"
            )
        self.running_mode = mode
        self._is_video = (mode == "video")

        run_mode = (vision.RunningMode.VIDEO if self._is_video
                    else vision.RunningMode.IMAGE)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=run_mode,
            num_poses=1,
            min_pose_detection_confidence=float(min_detection_confidence),
            min_pose_presence_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

        # Tracks the last timestamp fed to detect_for_video; the Tasks API
        # requires strictly-increasing ms timestamps in VIDEO mode.
        self._last_ts_ms = -1

    def detect(self, frame_bgr, frame_idx: int, t: float) -> "Optional[T.PoseObs]":
        """Run the landmarker on one BGR frame; return a PoseObs or None.

        frame_idx / t are stamped onto the returned observation (t is the clip
        time in seconds, used both as the PoseObs time and — scaled to ms — as
        the VIDEO-mode timestamp).
        """
        if frame_bgr is None:
            return None
        h, w = frame_bgr.shape[:2]

        # MediaPipe wants RGB; the camera/decoder gives us BGR (OpenCV).
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._is_video:
            ts_ms = int(t * 1000)
            if ts_ms <= self._last_ts_ms:        # enforce strictly increasing
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]
        if not landmarks:
            return None

        # Convert the 33 normalized landmarks to pixel coords + visibility.
        lm = np.empty((C.N_POSE_LANDMARKS, 2), np.float32)
        vis = np.empty(C.N_POSE_LANDMARKS, np.float32)
        n = min(len(landmarks), C.N_POSE_LANDMARKS)
        for i in range(n):
            p = landmarks[i]
            lm[i, 0] = p.x * w
            lm[i, 1] = p.y * h
            # Prefer visibility, fall back to presence, then 1.0 if neither.
            v = getattr(p, "visibility", None)
            if v is None:
                v = getattr(p, "presence", None)
            vis[i] = float(v) if v is not None else 1.0
        # Pad if the model ever returns fewer than 33 (defensive; shouldn't).
        for i in range(n, C.N_POSE_LANDMARKS):
            lm[i] = 0.0
            vis[i] = 0.0

        return T.PoseObs(frame_idx, float(t), lm, vis)

    def close(self):
        """Release the underlying MediaPipe landmarker."""
        lm = getattr(self, "_landmarker", None)
        if lm is not None:
            try:
                lm.close()
            except Exception:
                pass
            self._landmarker = None

    # Context-manager sugar so callers can `with PoseEstimator() as est:`.
    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
