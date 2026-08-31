"""
MediaPipe Hand Landmarker Interface
===================================

Integrates MediaPipe Tasks API (vision.HandLandmarker) to extract 21 keypoints
per hand in both 2D normalized screen space and 3D metric world coordinates.

Operates in continuous video tracking mode (`RunningMode.VIDEO`), leveraging
internal Kalman filter state estimation for temporal keypoint stability.
"""

from dataclasses import dataclass
import os
import time
from typing import Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

# =============================================================================
# 1. Public Data Structures
# =============================================================================

@dataclass
class Landmark2D:
    """
    2D normalized screen-space landmark coordinate.

    Attributes:
        x (float): Horizontal position normalized to [0.0, 1.0].
        y (float): Vertical position normalized to [0.0, 1.0] (0 = top, 1 = bottom).
        z (float): Relative pseudo-depth normalized around wrist depth.
    """
    x: float
    y: float
    z: float


@dataclass
class LandmarkWorld:
    """
    3D metric world-space landmark coordinate.

    Attributes:
        x (float): Horizontal coordinate in real-world meters.
        y (float): Vertical coordinate in real-world meters.
        z (float): Depth coordinate in real-world meters relative to wrist origin.
    """
    x: float
    y: float
    z: float


class HandResult:
    """
    Encapsulates all extracted geometric and semantic data for a single hand.

    Attributes:
        landmarks_2d (list[Landmark2D]): 21 normalized 2D landmark coordinates.
        landmarks_world (list[LandmarkWorld]): 21 metric 3D landmark coordinates.
        handedness (str): Semantic classification ('Left' or 'Right').
        handedness_score (float): Confidence score for handedness in [0.0, 1.0].
    """

    def __init__(
        self,
        landmarks_2d: list[Landmark2D],
        landmarks_world: list[LandmarkWorld],
        handedness: str,
        handedness_score: float,
    ) -> None:
        self.landmarks_2d: list[Landmark2D] = landmarks_2d
        self.landmarks_world: list[LandmarkWorld] = landmarks_world
        self.handedness: str = handedness
        self.handedness_score: float = handedness_score

    def __iter__(self):
        """Allow tuple-like unpacking: lm2d, lm_world, handedness, score."""
        return iter((
            self.landmarks_2d,
            self.landmarks_world,
            self.handedness,
            self.handedness_score,
        ))


# =============================================================================
# 2. MediaPipe Landmark Topology
# =============================================================================

class LM:
    """Named constant indices for the 21 MediaPipe hand landmark topology."""
    WRIST          = 0
    THUMB_CMC      = 1
    THUMB_MCP      = 2
    THUMB_IP       = 3
    THUMB_TIP      = 4
    INDEX_MCP      = 5
    INDEX_PIP      = 6
    INDEX_DIP      = 7
    INDEX_TIP      = 8
    MIDDLE_MCP     = 9
    MIDDLE_PIP     = 10
    MIDDLE_DIP     = 11
    MIDDLE_TIP     = 12
    RING_MCP       = 13
    RING_PIP       = 14
    RING_DIP       = 15
    RING_TIP       = 16
    PINKY_MCP      = 17
    PINKY_PIP      = 18
    PINKY_DIP      = 19
    PINKY_TIP      = 20


# =============================================================================
# 3. Hand Skeleton Connectivity
# =============================================================================
# Structural bone connections used for rendering overlay skeletons in debug mode.
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb ray
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index ray
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle ray
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring ray
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky ray
    (0, 17), (5, 9), (9, 13),              # Palm arch & transverse connections
]


# =============================================================================
# 4. Landmark Extractor Engine
# =============================================================================

class LandmarkExtractor:
    """
    MediaPipe Tasks HandLandmarker wrapper for streaming video inference.

    Configured in `RunningMode.VIDEO` to enable temporal tracking across successive
    frames. Enforces monotonic microsecond-resolution timestamps required by MediaPipe.

    Usage:
        >>> extractor = LandmarkExtractor(model_path="models/hand_landmarker.task")
        >>> results = extractor.extract(rgb_frame)
        >>> extractor.close()

    Hardware Note (Raspberry Pi Zero 2 W / Edge Deployment):
        Utilizes the float16 model asset for low memory footprint and high SIMD
        throughput. Downscaling to 256x256 / 320x320 provides real-time tracking.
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
        Initialize the MediaPipe HandLandmarker pipeline.

        Args:
            model_path:                  Filesystem path to hand_landmarker.task model.
            max_hands:                   Maximum number of hands to detect concurrently.
            min_detection_confidence:    Confidence threshold for initial hand detection.
            min_tracking_confidence:     Confidence threshold for temporal landmark tracking.
            min_presence_confidence:     Confidence threshold for hand presence evaluation.

        Raises:
            FileNotFoundError: If the specified model file does not exist on disk.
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
            running_mode=mp_vision.RunningMode.VIDEO,  # Enables temporal Kalman tracking
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time_ms: Optional[int] = None
        self._last_ts_ms: int = 0

        print(
            f"[LandmarkExtractor] HandLandmarker (Tasks API) initialized  "
            f"max_hands={max_hands}  "
            f"det_conf={min_detection_confidence}  "
            f"track_conf={min_tracking_confidence}"
        )

    def extract(self, rgb_frame: np.ndarray) -> list[HandResult]:
        """
        Execute landmark detection on an incoming RGB image frame.

        Args:
            rgb_frame: Preprocessed uint8 RGB image tensor (H x W x 3).

        Returns:
            list[HandResult]: Collection of detected hands containing 2D/3D landmarks
                              and handedness metadata. Empty list if no hands are found.
        """
        # Generate strictly monotonic millisecond timestamp required by MediaPipe VIDEO mode
        now_ms = int(time.perf_counter() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms

        # Wrap NumPy array into MediaPipe Image container
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection = self._landmarker.detect_for_video(mp_image, now_ms)

        if not detection.hand_landmarks:
            return []

        results: list[HandResult] = []

        for i, hand_lms in enumerate(detection.hand_landmarks):
            # Step 1: Extract 2D normalized screen landmarks
            lm2d = [
                Landmark2D(x=lm.x, y=lm.y, z=lm.z)
                for lm in hand_lms
            ]

            # Step 2: Extract 3D metric world landmarks (meters, wrist at origin)
            if detection.hand_world_landmarks and i < len(detection.hand_world_landmarks):
                lm_world = [
                    LandmarkWorld(x=lm.x, y=lm.y, z=lm.z)
                    for lm in detection.hand_world_landmarks[i]
                ]
            else:
                # Fallback to 2D landmarks if world coordinate stream is unavailable
                lm_world = [LandmarkWorld(x=lm.x, y=lm.y, z=lm.z) for lm in hand_lms]

            # Step 3: Extract handedness category and probability score
            handedness_label = "Right"
            handedness_score = 1.0
            if detection.handedness and i < len(detection.handedness):
                h_cats = detection.handedness[i]
                if h_cats:
                    handedness_label = h_cats[0].display_name  # 'Left' or 'Right'
                    handedness_score = h_cats[0].score

            results.append(HandResult(
                landmarks_2d=lm2d,
                landmarks_world=lm_world,
                handedness=handedness_label,
                handedness_score=handedness_score,
            ))

        return results

    def close(self) -> None:
        """Release underlying MediaPipe landmarker C++ pipeline resources."""
        if self._landmarker:
            self._landmarker.close()

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, *_) -> None:
        self.close()

