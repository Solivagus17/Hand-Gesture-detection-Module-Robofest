"""
Pipeline Configuration & Threshold Parameters
==============================================

Single source of truth for all pipeline settings, input sources, inference
resolutions, and geometric gesture classifier thresholds.

All thresholds and runtime parameters can be modified here without changing
any downstream modules.
"""

import os as _os

# =============================================================================
# 1. Model & Asset Configuration
# =============================================================================

# Path to the MediaPipe HandLandmarker model file (Tasks API format, float16).
# Download one-time asset via: python download_model.py
MODEL_PATH: str = _os.path.join(
    _os.path.dirname(_os.path.dirname(__file__)),  # project root directory
    "models",
    "hand_landmarker.task",
)

# =============================================================================
# 2. Camera & Ingestion Settings
# =============================================================================

# Camera source for cv2.VideoCapture:
#   - 0: Default integrated webcam (e.g. laptop)
#   - 1: Secondary external USB camera
#   - '/dev/video0': Luxonis OAK-D Lite (UVC mode) or V4L2 device node
#   - GStreamer pipeline string: Hardware-accelerated CSI/camera pipeline
CAMERA_SOURCE: int = 0

# Native camera capture resolution (requested from device).
# On resource-constrained edge boards like Raspberry Pi Zero 2 W, 640x480 or
# 1280x720 can be used depending on USB bus and camera capabilities.
CAMERA_WIDTH: int = 1280
CAMERA_HEIGHT: int = 720

# =============================================================================
# 3. Processing & Inference Resolution
# =============================================================================

# Frames are downsampled to this working resolution prior to MediaPipe execution.
# Keeps CPU utilization consistent across development laptops and embedded targets:
#   - Laptop: 320x320 yields 30+ fps.
#   - Raspberry Pi Zero 2 W: 320x320 yields ~12–15 fps; 256x256 yields ~18–20 fps.
WORKING_WIDTH: int = 320
WORKING_HEIGHT: int = 320

# =============================================================================
# 4. MediaPipe HandLandmarker Parameters
# =============================================================================

MAX_HANDS: int = 1                     # Track primary gesturing hand only
MIN_DETECTION_CONFIDENCE: float = 0.6  # Minimum detection score (raise in bright/outdoor setups)
MIN_TRACKING_CONFIDENCE: float = 0.5   # Minimum tracking score for frame-to-frame continuity

# =============================================================================
# 5. Temporal Smoothing Parameters
# =============================================================================

# Number of consecutive identical classifications required to confirm a gesture.
# Higher values eliminate false positives; lower values reduce confirmation lag.
#   - Laptop (at ~30 fps): N=10 corresponds to ~0.33s confirmation latency.
#   - Raspberry Pi Zero 2 W (at ~12 fps): N=8 corresponds to ~0.67s confirmation latency.
SMOOTHING_WINDOW_N: int = 10

# =============================================================================
# 6. Geometric Gesture Classification Thresholds
# =============================================================================
# Tuned via empirical distribution analysis using collect_samples.py CSV logs.

# When True, only "forward" is recognized; all other gestures return "none".
# Set False to re-enable pause, scan_right, and scan_left classification.
ONLY_FORWARD: bool = True

# -----------------------------------------------------------------------------
# 6.1 FORWARD Gesture — Pointing (Index finger extended upwards)
# -----------------------------------------------------------------------------
# Classification Criteria:
#   1. index_curl < INDEX_POINT_THRESHOLD:
#      Index finger is fully extended (curl ratio close to 0).
#   2. index_dominance > INDEX_DOMINANCE_THRESHOLD:
#      Index tip is significantly higher in image coordinates than the mean
#      height of middle, ring, and pinky tips, normalized by hand scale.
#      Operates in 2D image space (Y-axis) and is invariant to palm rotation.
INDEX_POINT_THRESHOLD: float = 0.45      # Index curl below this value indicates extension
INDEX_DOMINANCE_THRESHOLD: float = 0.60  # Minimum vertical elevation over other fingertips

# -----------------------------------------------------------------------------
# 6.2 PAUSE Gesture & Hand Closure (Fist vs Open Hand)
# -----------------------------------------------------------------------------
# Classification Criteria:
#   - avg_curl > CURL_FIST_THRESHOLD: Closed fist -> triggers "pause".
#   - avg_curl < CURL_OPEN_THRESHOLD: Open hand -> qualifies for scan evaluation.
#   - CURL_OPEN_THRESHOLD <= avg_curl <= CURL_FIST_THRESHOLD:
#     Ambiguous transition dead-zone -> outputs "none" to guard against false triggers.
CURL_FIST_THRESHOLD: float = 0.50  # Average curl across fingers above this indicates fist
CURL_OPEN_THRESHOLD: float = 0.35  # Average curl below this indicates extended fingers

# -----------------------------------------------------------------------------
# 6.3 Palm Normal Vector (Dorsal vs Palmar Orientation)
# -----------------------------------------------------------------------------
# Evaluated via signed Z-component of palm normal vector (cross-product of wrist-MCP):
#   - palm_normal_z > +PALMAR_THRESHOLD: Palm facing toward camera.
#   - palm_normal_z < -DORSAL_THRESHOLD: Dorsal (back of hand) facing toward camera.
#   - Intermediate values indicate edge-on/profile orientations -> outputs "none".
PALMAR_THRESHOLD: float = 0.20
DORSAL_THRESHOLD: float = 0.20

# -----------------------------------------------------------------------------
# 6.4 Finger Spread Scores (SCAN_RIGHT vs SCAN_LEFT)
# -----------------------------------------------------------------------------
# Normalized mean distance between adjacent fingertips:
#   - SPREAD_SCANRIGHT: Dorsal orientation with spread BELOW this -> "scan_right" (fingers together).
#   - SPREAD_SCANLEFT:  Palmar orientation with spread ABOVE this -> "scan_left" (fingers spread).
SPREAD_SCANRIGHT: float = 0.30   # Dorsal: fingers closed/parallel
SPREAD_SCANLEFT: float = 0.22    # Palmar: fingers spread apart

# =============================================================================
# 7. Runtime & Performance Optimization
# =============================================================================

# Enable OpenCV graphical telemetry and visual feedback overlay.
# Set to False in production on Raspberry Pi Zero 2 W to save ~20% CPU overhead.
DEBUG_MODE: bool = True

# Frame skipping stride for inference:
#   - 1: Execute MediaPipe inference on every frame (standard laptop mode).
#   - 2: Execute MediaPipe on every 2nd frame (recommended for Raspberry Pi Zero 2 W).
FRAME_SKIP: int = 1

