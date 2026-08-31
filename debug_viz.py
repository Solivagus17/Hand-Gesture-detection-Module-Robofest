"""
Debug Visualization & Telemetry Overlay
=======================================

Renders real-time visual diagnostic overlays using native OpenCV drawing primitives.
Draws 21-landmark hand skeleton wireframes, state transition progress bars,
numerical geometric features, and confirmation indicator boundaries.

Design Note:
    Imported lazily and executed only when `config.DEBUG_MODE = True`.
    In headless or edge production mode (e.g. Raspberry Pi Zero 2 W), this module is
    bypassed to minimize CPU cycles and memory footprint.
"""

from typing import Optional
import cv2
import numpy as np

from gesture_module.classifier import (
    GESTURE_FORWARD,
    GESTURE_NONE,
    GESTURE_PAUSE,
    GESTURE_SCAN_LEFT,
    GESTURE_SCAN_RIGHT,
)
from gesture_module.landmark_extractor import HAND_CONNECTIONS, HandResult

# =============================================================================
# 1. Visual Styling & Color Palette (BGR)
# =============================================================================

_COLOURS: dict[str, tuple[int, int, int]] = {
    GESTURE_FORWARD:    (80,  210,   0),    # Vivid green
    GESTURE_PAUSE:      (0,    60, 220),    # Crimson blue/red
    GESTURE_SCAN_RIGHT: (0,   180, 255),    # Amber / orange
    GESTURE_SCAN_LEFT:  (200,  80, 255),    # Violet / magenta
    GESTURE_NONE:       (100, 100, 100),    # Neutral grey
}

_FONT: int = cv2.FONT_HERSHEY_SIMPLEX
_FONT_THICK: int = 1
_SMALL_SCALE: float = 0.42
_MED_SCALE: float = 0.55


# =============================================================================
# 2. Main Diagnostic Overlay Renderer
# =============================================================================

def draw_debug(
    display_frame: np.ndarray,
    hand_results: list[HandResult],
    raw_gesture: str,
    confirmed_gesture: str,
    features: Optional[dict],
    streak: int,
    window_size: int,
    fps: float,
) -> np.ndarray:
    """
    Render full diagnostic telemetry and landmark wireframes onto display frame.

    Args:
        display_frame:     Full-resolution BGR image array (modified in-place).
        hand_results:      Collection of detected HandResult objects.
        raw_gesture:       Instantaneous per-frame classification string.
        confirmed_gesture: Smoothed consensus gesture string.
        features:          Dictionary of computed geometric telemetry metrics.
        streak:            Current consecutive identical frame count.
        window_size:       Target consensus window length (N).
        fps:               Estimated processing throughput in frames per second.

    Returns:
        np.ndarray: Annotated BGR frame with visual telemetry overlays.
    """
    h, w = display_frame.shape[:2]
    colour = _COLOURS.get(confirmed_gesture, _COLOURS[GESTURE_NONE])

    # -------------------------------------------------------------------------
    # Layer 1: Hand Skeleton Wireframe & Keypoints
    # -------------------------------------------------------------------------
    for hand_result in hand_results:
        _draw_hand(display_frame, hand_result.landmarks_2d, w, h, colour)

    # -------------------------------------------------------------------------
    # Layer 2: Semi-Transparent Header Bar
    # -------------------------------------------------------------------------
    bar_h = 40
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, display_frame, 0.35, 0, display_frame)

    # Confirmed gesture state
    gesture_label = confirmed_gesture.upper() if confirmed_gesture != GESTURE_NONE else "---"
    cv2.putText(
        display_frame, gesture_label, (8, 28),
        _FONT, 0.85, colour, 2, cv2.LINE_AA
    )

    # Raw per-frame classification
    raw_col = _COLOURS.get(raw_gesture, _COLOURS[GESTURE_NONE])
    cv2.putText(
        display_frame, f"raw: {raw_gesture}", (210, 26),
        _FONT, _MED_SCALE, raw_col, _FONT_THICK, cv2.LINE_AA
    )

    # Processing throughput (FPS)
    cv2.putText(
        display_frame, f"{fps:.1f} fps", (w - 88, 26),
        _FONT, _MED_SCALE, (170, 170, 170), _FONT_THICK, cv2.LINE_AA
    )

    # -------------------------------------------------------------------------
    # Layer 3: Temporal Smoothing Progress Bar
    # -------------------------------------------------------------------------
    bar_y = bar_h
    progress = min(streak / max(window_size, 1), 1.0)
    filled_w = int(w * progress)
    cv2.rectangle(display_frame, (0, bar_y), (w, bar_y + 5), (40, 40, 40), -1)
    cv2.rectangle(display_frame, (0, bar_y), (filled_w, bar_y + 5), colour, -1)

    cv2.putText(
        display_frame, f"{streak}/{window_size}", (w - 65, bar_y + 14),
        _FONT, 0.38, (170, 170, 170), 1, cv2.LINE_AA
    )

    # -------------------------------------------------------------------------
    # Layer 4: Geometric Feature Telemetry Panel
    # -------------------------------------------------------------------------
    if features:
        _draw_feature_panel(display_frame, features, h)

    # -------------------------------------------------------------------------
    # Layer 5: Active Gesture Border Highlight
    # -------------------------------------------------------------------------
    if confirmed_gesture != GESTURE_NONE:
        cv2.rectangle(display_frame, (0, 0), (w - 1, h - 1), colour, 3)

    return display_frame


# =============================================================================
# 3. Landmark & Bone Wireframe Sub-Renderer
# =============================================================================

def _draw_hand(
    frame: np.ndarray,
    landmarks_2d: list,
    frame_w: int,
    frame_h: int,
    accent_colour: tuple[int, int, int],
) -> None:
    """
    Render hand skeleton segments and joints using OpenCV drawing calls.

    Args:
        frame:         Target BGR frame (modified in-place).
        landmarks_2d:  List of normalized 2D Landmark2D objects.
        frame_w:       Image frame width in pixels.
        frame_h:       Image frame height in pixels.
        accent_colour: Active BGR color triplet.
    """
    # Denormalize coordinates to integer pixel positions
    pts = [
        (int(lm.x * frame_w), int(lm.y * frame_h))
        for lm in landmarks_2d
    ]

    # Draw kinematic bone connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(pts) and end_idx < len(pts):
            cv2.line(
                frame, pts[start_idx], pts[end_idx],
                accent_colour, 2, cv2.LINE_AA
            )

    # Draw joint landmark circles with high-contrast borders
    for i, (px, py) in enumerate(pts):
        radius = 4 if i in (4, 8, 12, 16, 20) else 2  # Larger radius for fingertips
        cv2.circle(frame, (px, py), radius + 1, (0, 0, 0), -1)        # Outer contrast ring
        cv2.circle(frame, (px, py), radius, (255, 255, 255), -1)     # Core joint indicator


# =============================================================================
# 4. Telemetry Metric Table Sub-Renderer
# =============================================================================

def _draw_feature_panel(frame: np.ndarray, features: dict, frame_h: int) -> None:
    """
    Render HUD telemetry panel at bottom-left displaying calculated feature metrics.

    Args:
        frame:    Target BGR frame (modified in-place).
        features: Dictionary of calculated geometric features.
        frame_h:  Image frame height in pixels.
    """
    panel_x = 8
    panel_y0 = frame_h - 165
    line_h = 19
    panel_w = 235

    # Semi-transparent background card
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y0 - 6), (panel_w, frame_h - 2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def put(text: str, row: int, col=(200, 200, 200)) -> None:
        cv2.putText(
            frame, text, (panel_x, panel_y0 + row * line_h),
            _FONT, _SMALL_SCALE, col, _FONT_THICK, cv2.LINE_AA
        )

    avg_curl = features.get("avg_curl", 0.0)
    index_curl = features.get("index_curl", 0.0)
    dominance = features.get("index_dominance", 0.0)
    spread = features.get("spread_score", 0.0)
    normal_z = features.get("palm_normal_z", 0.0)
    idx_tip_dir = features.get("index_tip_dir_y", 0.0)
    handedness = features.get("handedness", "?")
    per_f = features.get("per_finger_curl", [])

    put(f"[Features]  hand: {handedness}", 0, (220, 220, 100))
    put(f"avg_curl:    {avg_curl:.3f}", 1, _thresh_col(avg_curl, 0.35, 0.50))
    put(f"idx_curl:    {index_curl:.3f}", 2, _thresh_col(1.0 - index_curl, 0.55, 0.75))
    put(f"idx_dom:     {dominance:.3f}  <-- fwd", 3, _thresh_col(dominance, 0.40, 0.65))
    put(f"spread:      {spread:.3f}", 4, _thresh_col(spread, 0.18, 0.28))
    put(f"palm_norm_z: {normal_z:+.3f}", 5, _orient_col(normal_z))
    put(f"idx_tip_dir: {idx_tip_dir:+.3f}", 6, _thresh_col(-idx_tip_dir, 0.05, 0.15))

    if per_f:
        per_str = " ".join(f"{c:.2f}" for c in per_f)
        put(f"I/M/R/P: {per_str}", 7, (150, 150, 150))


def _thresh_col(val: float, lo: float, hi: float) -> tuple[int, int, int]:
    """Colorize metrics relative to threshold boundaries: Green=high, Cyan=mid, Blue=low."""
    if val > hi:
        return (80, 220, 80)
    if val > lo:
        return (80, 210, 210)
    return (80, 80, 220)


def _orient_col(nz: float) -> tuple[int, int, int]:
    """Colorize palm orientation: Green=Palmar, Blue=Dorsal, Cyan=Edge/Profile."""
    if nz > 0.20:
        return (80, 220, 80)
    if nz < -0.20:
        return (80, 80, 220)
    return (80, 200, 210)
