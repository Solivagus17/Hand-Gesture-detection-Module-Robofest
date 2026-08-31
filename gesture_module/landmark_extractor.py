# gesture_module/landmark_extractor.py
# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe Tasks API wrapper (mediapipe >= 1.0.0).
# Uses HandLandmarker (the new Tasks API) instead of the legacy
# mp.solutions.hands API (which was removed in 1.0.0).
#
# Requires the hand_landmarker.task model file.
# Run: python download_model.py  (once, before first use)
# ─────────────────────────────────────────────────────────────────────────────

import os
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from dataclasses import dataclass
from typing import Optional


# ── Public data types ─────────────────────────────────────────────────────────

@dataclass
class Landmark2D:
    """One 2D normalized landmark (x, y in [0,1]; z is pseudo-depth)."""
    x: float
    y: float
    z: float


@dataclass
class LandmarkWorld:
    """One 3D world-space landmark in metres, centred at the wrist."""
    x: float
    y: float
    z: float


class HandResult:
    """All information for one detected hand."""
    def __init__(
        self,
        landmarks_2d: list,
        landmarks_world: list,
        handedness: str,
        handedness_score: float,
    ) -> None:
        self.landmarks_2d: list[Landmark2D] = landmarks_2d
        self.landmarks_world: list[LandmarkWorld] = landmarks_world
        self.handedness: str = handedness
        self.handedness_score: float = handedness_score

    def __iter__(self):
        return iter((self.landmarks_2d, self.landmarks_world,
                     self.handedness, self.handedness_score))


# ── MediaPipe landmark indices ────────────────────────────────────────────────

class LM:
    """Named indices into the 21-landmark list returned by MediaPipe Hands."""
    WRIST          = 0
    THUMB_CMC      = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
    INDEX_MCP      = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
    MIDDLE_MCP     = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
    RING_MCP       = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
    PINKY_MCP      = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20


# ── Hand skeleton connections for manual drawing ──────────────────────────────
# Used by debug_viz.py (we draw manually since mp.solutions.drawing_utils
# is not available in mediapipe 1.0+)
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0,1),(1,2),(2,3),(3,4),           # thumb
    (0,5),(5,6),(6,7),(7,8),           # index finger
    (5,9),(9,10),(10,11),(11,12),      # middle finger
    (9,13),(13,14),(14,15),(15,16),    # ring finger
    (13,17),(17,18),(18,19),(19,20),   # pinky
    (0,17),(5,9),(9,13),               # palm cross connections
]


# ── Extractor class ───────────────────────────────────────────────────────────

class LandmarkExtractor:
    """
    MediaPipe HandLandmarker (Tasks API) wrapper for mediapipe >= 1.0.0.

    Uses VIDEO running mode for low-latency frame-by-frame inference with
    temporal tracking.  Timestamps must increase monotonically.

    Usage:
        extractor = LandmarkExtractor(model_path='models/hand_landmarker.task')
        results = extractor.extract(rgb_frame)   # list[HandResult]
        extractor.close()

    Pi 5 note:
        The float16 model variant (default download) is recommended.
        Set model_complexity=0 (lite) in the download URL for Pi 5 if needed.
    """

    def __init__(
        self,
        model_path: str,
        max_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
    ) -> None:
        """
        Args:
            model_path:                  Path to hand_landmarker.task file.
            max_hands:                   Maximum hands to detect.
            min_detection_confidence:    Detection confidence threshold.
            min_tracking_confidence:     Tracking confidence threshold.
            min_presence_confidence:     Hand presence confidence threshold.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"\n[LandmarkExtractor] Model file not found: {model_path!r}\n"
                "  Run: python download_model.py\n"
                "  to download hand_landmarker.task (~29 MB, one-time setup).\n"
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,   # enables tracking
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time_ms: Optional[int] = None   # set on first frame
        self._last_ts_ms: int = 0

        print(
            f"[LandmarkExtractor] HandLandmarker (Tasks API) initialized  "
            f"max_hands={max_hands}  "
            f"det_conf={min_detection_confidence}  "
            f"track_conf={min_tracking_confidence}"
        )

    def extract(self, rgb_frame: np.ndarray) -> list[HandResult]:
        """
        Run hand landmark detection on one RGB frame.

        Args:
            rgb_frame: uint8 RGB ndarray (already preprocessed to working res).

        Returns:
            List of HandResult (one per detected hand).  Empty if no hands found.
        """
        # Build monotonically increasing timestamp in milliseconds.
        # MediaPipe VIDEO mode requires this; it uses it for Kalman tracking.
        now_ms = int(time.perf_counter() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1   # guarantee monotonic increase
        self._last_ts_ms = now_ms

        # Wrap numpy array in MediaPipe Image (zero-copy when possible)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection = self._landmarker.detect_for_video(mp_image, now_ms)

        if not detection.hand_landmarks:
            return []

        results: list[HandResult] = []

        for i, hand_lms in enumerate(detection.hand_landmarks):
            # 2D normalized landmarks (x, y in [0,1])
            lm2d = [
                Landmark2D(x=lm.x, y=lm.y, z=lm.z)
                for lm in hand_lms
            ]

            # 3D world landmarks (metres, wrist at origin)
            if detection.hand_world_landmarks and i < len(detection.hand_world_landmarks):
                lm_world = [
                    LandmarkWorld(x=lm.x, y=lm.y, z=lm.z)
                    for lm in detection.hand_world_landmarks[i]
                ]
            else:
                # Graceful fallback: use 2D as proxy (palm normal less accurate)
                lm_world = [LandmarkWorld(x=lm.x, y=lm.y, z=lm.z) for lm in hand_lms]

            # Handedness
            handedness_label = "Right"
            handedness_score = 1.0
            if detection.handedness and i < len(detection.handedness):
                h_cats = detection.handedness[i]
                if h_cats:
                    handedness_label = h_cats[0].display_name   # 'Left' or 'Right'
                    handedness_score = h_cats[0].score

            results.append(HandResult(
                landmarks_2d=lm2d,
                landmarks_world=lm_world,
                handedness=handedness_label,
                handedness_score=handedness_score,
            ))

        return results

    def close(self) -> None:
        """Release HandLandmarker resources."""
        if self._landmarker:
            self._landmarker.close()

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, *_) -> None:
        self.close()
