# debug_viz.py
# ─────────────────────────────────────────────────────────────────────────────
# Debug visualization overlay.
# Draws landmarks manually (mp.solutions.drawing_utils removed in mediapipe 1.0+).
# All landmark drawing uses raw OpenCV calls over the HAND_CONNECTIONS list
# exported from landmark_extractor.py.
#
# Imported ONLY when config.DEBUG_MODE = True.  Zero overhead on Pi 5 build.
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
from gesture_module.landmark_extractor import HandResult, HAND_CONNECTIONS
from gesture_module.classifier import (
    GESTURE_NONE, GESTURE_FORWARD, GESTURE_PAUSE,
    GESTURE_SCAN_RIGHT, GESTURE_SCAN_LEFT,
)

# ── Colour scheme (BGR) ───────────────────────────────────────────────────────
_COLOURS = {
    GESTURE_FORWARD:    (80,  210,  0),    # vivid green
    GESTURE_PAUSE:      (0,   60,  220),   # strong blue
    GESTURE_SCAN_RIGHT: (0,   180, 255),   # amber-orange
    GESTURE_SCAN_LEFT:  (200, 80,  255),   # violet
    GESTURE_NONE:       (100, 100, 100),   # grey
}

_FONT        = cv2.FONT_HERSHEY_SIMPLEX
_FONT_THICK  = 1
_SMALL_SCALE = 0.42
_MED_SCALE   = 0.55


def draw_debug(
    display_frame: np.ndarray,
    hand_results: list[HandResult],
    raw_gesture: str,
    confirmed_gesture: str,
    features: dict | None,
    streak: int,
    window_size: int,
    fps: float,
) -> np.ndarray:
    """
    Render the full debug overlay onto display_frame (in-place).

    Args:
        display_frame:     BGR frame at display resolution (native camera size).
        hand_results:      List of HandResult from LandmarkExtractor.
        raw_gesture:       Per-frame raw classification (may be noisy).
        confirmed_gesture: Smoothed/confirmed gesture label.
        features:          Dict of computed geometric features, or None.
        streak:            Current consecutive-frame streak count.
        window_size:       Smoothing N (for progress bar).
        fps:               Measured frames per second.

    Returns:
        The annotated frame (same object, modified in-place).
    """
    h, w = display_frame.shape[:2]
    colour = _COLOURS.get(confirmed_gesture, _COLOURS[GESTURE_NONE])

    # ── 1. Landmarks + skeleton ───────────────────────────────────────────────
    for hand_result in hand_results:
        _draw_hand(display_frame, hand_result.landmarks_2d, w, h, colour)

    # ── 2. Semi-transparent top status bar ────────────────────────────────────
    bar_h = 40
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, display_frame, 0.35, 0, display_frame)

    # Confirmed gesture label — large, colour-coded
    gesture_label = confirmed_gesture.upper() if confirmed_gesture != GESTURE_NONE else "---"
    cv2.putText(display_frame, gesture_label, (8, 28),
                _FONT, 0.85, colour, 2, cv2.LINE_AA)

    # Raw per-frame gesture
    raw_col = _COLOURS.get(raw_gesture, _COLOURS[GESTURE_NONE])
    cv2.putText(display_frame, f"raw: {raw_gesture}", (210, 26),
                _FONT, _MED_SCALE, raw_col, _FONT_THICK, cv2.LINE_AA)

    # FPS
    cv2.putText(display_frame, f"{fps:.1f} fps", (w - 88, 26),
                _FONT, _MED_SCALE, (170, 170, 170), _FONT_THICK, cv2.LINE_AA)

    # ── 3. Confirmation progress bar ──────────────────────────────────────────
    bar_y = bar_h
    progress  = min(streak / max(window_size, 1), 1.0)
    filled_w  = int(w * progress)
    cv2.rectangle(display_frame, (0, bar_y), (w,        bar_y + 5), (40, 40, 40), -1)
    cv2.rectangle(display_frame, (0, bar_y), (filled_w, bar_y + 5), colour,       -1)

    # Streak counter text next to bar
    cv2.putText(display_frame, f"{streak}/{window_size}", (w - 65, bar_y + 14),
                _FONT, 0.38, (170, 170, 170), 1, cv2.LINE_AA)

    # ── 4. Feature panel ─────────────────────────────────────────────────────
    if features:
        _draw_feature_panel(display_frame, features, h)

    # ── 5. Confirmation border flash ─────────────────────────────────────────
    if confirmed_gesture != GESTURE_NONE:
        cv2.rectangle(display_frame, (0, 0), (w - 1, h - 1), colour, 3)

    return display_frame


# ── Landmark drawing (manual — no mp.solutions.drawing_utils) ────────────────

def _draw_hand(
    frame: np.ndarray,
    landmarks_2d: list,
    frame_w: int,
    frame_h: int,
    accent_colour: tuple[int, int, int],
) -> None:
    """Draw hand skeleton using raw OpenCV calls."""
    # Convert normalized [0,1] coords to pixel coords
    pts = [
        (int(lm.x * frame_w), int(lm.y * frame_h))
        for lm in landmarks_2d
    ]

    # Draw connections
    for (start_idx, end_idx) in HAND_CONNECTIONS:
        if start_idx < len(pts) and end_idx < len(pts):
            cv2.line(frame, pts[start_idx], pts[end_idx],
                     accent_colour, 2, cv2.LINE_AA)

    # Draw landmark circles
    for i, (px, py) in enumerate(pts):
        # Fingertips (4,8,12,16,20) slightly larger
        radius = 4 if i in (4, 8, 12, 16, 20) else 2
        cv2.circle(frame, (px, py), radius + 1, (0, 0, 0), -1)       # black outline
        cv2.circle(frame, (px, py), radius,     (255, 255, 255), -1)  # white fill


# ── Feature panel ─────────────────────────────────────────────────────────────

def _draw_feature_panel(frame: np.ndarray, features: dict, frame_h: int) -> None:
    """Draw feature values in a semi-transparent panel at the bottom-left."""
    panel_x      = 8
    panel_y0     = frame_h - 165
    line_h       = 19
    panel_w      = 235

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y0 - 6), (panel_w, frame_h - 2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def put(text: str, row: int, col=(200, 200, 200)) -> None:
        cv2.putText(frame, text, (panel_x, panel_y0 + row * line_h),
                    _FONT, _SMALL_SCALE, col, _FONT_THICK, cv2.LINE_AA)

    avg_curl      = features.get("avg_curl",         0.0)
    index_curl    = features.get("index_curl",        0.0)
    dominance     = features.get("index_dominance",   0.0)
    spread        = features.get("spread_score",      0.0)
    normal_z      = features.get("palm_normal_z",     0.0)
    idx_tip_dir   = features.get("index_tip_dir_y",   0.0)
    handedness    = features.get("handedness",        "?")
    per_f         = features.get("per_finger_curl",   [])

    put(f"[Features]  hand: {handedness}",            0, (220, 220, 100))
    put(f"avg_curl:    {avg_curl:.3f}",                1, _thresh_col(avg_curl, 0.35, 0.50))
    put(f"idx_curl:    {index_curl:.3f}",              2, _thresh_col(1 - index_curl, 0.55, 0.75))
    put(f"idx_dom:     {dominance:.3f}  <-- fwd",     3, _thresh_col(dominance, 0.40, 0.65))
    put(f"spread:      {spread:.3f}",                  4, _thresh_col(spread, 0.18, 0.28))
    put(f"palm_norm_z: {normal_z:+.3f}",               5, _orient_col(normal_z))
    put(f"idx_tip_dir: {idx_tip_dir:+.3f}",            6, _thresh_col(-idx_tip_dir, 0.05, 0.15))
    if per_f:
        per_str = " ".join(f"{c:.2f}" for c in per_f)
        put(f"I/M/R/P: {per_str}",                    7, (150, 150, 150))


def _thresh_col(val, lo, hi):
    """Blue=low, cyan=mid, green=high — shows where a value sits relative to thresholds."""
    if val > hi:   return (80, 220, 80)
    if val > lo:   return (80, 210, 210)
    return (80, 80, 220)


def _orient_col(nz):
    """Green=palmar, blue=dorsal, cyan=edge."""
    if nz > 0.20:  return (80, 220, 80)
    if nz < -0.20: return (80, 80, 220)
    return (80, 200, 210)
