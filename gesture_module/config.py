# gesture_module/config.py
# ─────────────────────────────────────────────────────────────────────────────
# SINGLE SOURCE OF TRUTH for all tunable parameters.
# mediapipe 1.0+ uses the Tasks API — requires a .task model file.
# Run: python download_model.py  (once) to fetch the model.
# Edit this file to tune the classifier without touching any other module.
# ─────────────────────────────────────────────────────────────────────────────

# ── Camera ───────────────────────────────────────────────────────────────────
# Source for OpenCV VideoCapture:
#   0 = default webcam (laptop)
#   1 = second USB camera
#   '/dev/video0' = explicit Pi 5 USB camera path
#   'libcamera' or a GStreamer pipeline string = Pi 5 CSI camera
# Path to the MediaPipe HandLandmarker model file (Tasks API, mediapipe 1.0+).
# Download with: python download_model.py
import os as _os
MODEL_PATH: str = _os.path.join(
    _os.path.dirname(_os.path.dirname(__file__)),  # project root
    "models",
    "hand_landmarker.task",
)

CAMERA_SOURCE: int = 0

# Native capture resolution (what we ask the camera to deliver).
# On Pi 5, lower this to 640×480 to reduce USB bandwidth if needed.
CAMERA_WIDTH: int = 1280
CAMERA_HEIGHT: int = 720

# ── Working Resolution ────────────────────────────────────────────────────────
# Frames are downscaled to this before MediaPipe runs.
# Keeps CPU load consistent between laptop and Pi 5.
# Pi 5 note: 320×320 gives ~12–15 fps; 256×256 gives ~18–20 fps.
# Laptop note: either is fine at 30+ fps.
WORKING_WIDTH: int = 320
WORKING_HEIGHT: int = 320

# ── MediaPipe Hands ──────────────────────────────────────────────────────────
MAX_HANDS: int = 1                     # Only track the primary gesturing hand
MIN_DETECTION_CONFIDENCE: float = 0.6  # Raise to 0.75 for outdoor/bright light
MIN_TRACKING_CONFIDENCE: float = 0.5   # Lower = more aggressive tracking recovery

# ── Temporal Smoothing ───────────────────────────────────────────────────────
# A gesture must appear in ALL N consecutive frames before it is "confirmed".
# Raise N to reduce false triggers; lower to reduce latency.
# Pi 5 tip: at 12 fps, N=8 gives ~0.67s confirmation lag.
# Laptop tip: at 30 fps, N=10 gives ~0.33s confirmation lag.
SMOOTHING_WINDOW_N: int = 10

# ── Gesture Classification Thresholds ────────────────────────────────────────
# These are the primary levers for tuning. Use collect_samples.py to generate
# CSVs, then inspect the feature distributions to set these boundaries.

# ── "forward" gesture — pointing (index only, pointing up) ─────────────────
# "forward" is triggered by a pointing gesture:
#
#   index_curl < INDEX_POINT_THRESHOLD
#       The index finger is clearly extended (curl ratio close to 0).
#
#   index_dominance > INDEX_DOMINANCE_THRESHOLD
#       The index tip is significantly HIGHER in the image than the mean of
#       the other three fingertips, normalised by hand size.  This is the
#       primary discriminator.  It works at any palm orientation because it
#       measures image-space Y positions, not 3D curl angles — so a palm-
#       facing hand with fingers curled down still reads high dominance.
#
# Tune INDEX_POINT_THRESHOLD UP   if index is not being detected as extended.
# Tune INDEX_DOMINANCE_THRESHOLD DOWN if the gesture is still not triggering.
INDEX_POINT_THRESHOLD:    float = 0.45  # index curl BELOW this = extended
INDEX_DOMINANCE_THRESHOLD: float = 0.60  # index tip this much above other tips (normalised)

# ── Fist / open-hand thresholds ───────────────────────────────────────────────
# avg_curl > CURL_FIST_THRESHOLD  →  "pause" (closed fist)
# avg_curl < CURL_OPEN_THRESHOLD  →  fingers considered extended
# The gap between them is a dead-zone → "none" (protects scan gestures from
# being triggered by sloppy fists or half-open hands).
#
# Lowered from 0.60 to 0.50:  real fists often don't reach 0.60 in 2D because
# a knuckle-toward-camera fist has foreshortened TIP→MCP distances.
CURL_FIST_THRESHOLD: float = 0.50   # Above this = fist
CURL_OPEN_THRESHOLD: float = 0.35   # Below this = all fingers open/extended

# ── Palm Normal (dorsal vs palmar) ────────────────────────────────────────────
# palm_normal_z * handedness_sign:
#   > +PALMAR_THRESHOLD  → palmar side toward camera  (scan_left)
#   < -DORSAL_THRESHOLD  → dorsal/back of hand toward camera (scan_right)
#   In between           → edge angle → "none"
PALMAR_THRESHOLD: float = 0.20
DORSAL_THRESHOLD: float = 0.20

# ── Finger Spread ────────────────────────────────────────────────────────────
# Split into two thresholds so scan_right and scan_left can be tuned
# independently — they were previously both gated by a single value which
# forced a tradeoff.
#
# SPREAD_SCANRIGHT: dorsal hand + spread BELOW this = scan_right.
#   Raised to 0.30 because a natural dorsal open hand reads ~0.23 at rest.
#
# SPREAD_SCANLEFT: palmar hand + spread ABOVE this = scan_left.
#   Kept at 0.22 — an open spread palm easily exceeds this.
SPREAD_SCANRIGHT: float = 0.30   # dorsal  — fingers together if BELOW this
SPREAD_SCANLEFT:  float = 0.22   # palmar  — fingers spread   if ABOVE this

# ── Debug Mode ───────────────────────────────────────────────────────────────
# Set True to display landmark overlay, feature values, gesture labels.
# Set False for competition deployment on Pi 5 (saves ~20% CPU).
DEBUG_MODE: bool = True

# ── Frame-skip Optimization (Pi 5) ───────────────────────────────────────────
# Run MediaPipe only every Nth frame to save CPU.
# 1 = process every frame (laptop default)
# 2 = process every other frame (Pi 5 recommended if fps < 10)
FRAME_SKIP: int = 1
