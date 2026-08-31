# gesture_module/preprocessor.py
# ─────────────────────────────────────────────────────────────────────────────
# Frame preprocessing — downscale + colour conversion.
# Stateless pure function: takes a raw BGR frame, returns a working-resolution
# RGB frame ready for MediaPipe.
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np


def preprocess(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """
    Downscale a raw BGR camera frame to the working resolution and convert to RGB.

    The downscale uses INTER_AREA interpolation, which is the best choice for
    shrinking images: it averages pixels in the source area, giving cleaner
    edges and less aliasing than INTER_LINEAR — important for landmark quality.

    Args:
        frame:    Raw BGR ndarray from cv2.VideoCapture.read().
        target_w: Working width  (e.g. 320).
        target_h: Working height (e.g. 320).

    Returns:
        RGB ndarray of shape (target_h, target_w, 3), dtype uint8.
        Ready to pass directly to MediaPipe Hands.

    Pi 5 note:
        This resize is very fast (pure C in OpenCV).  It is not the bottleneck —
        MediaPipe inference dominates the budget.  Do not skip this step even if
        the camera already delivers a small frame; it guarantees consistent
        working resolution regardless of camera source.
    """
    if frame is None or frame.size == 0:
        raise ValueError("[preprocessor] Received empty or None frame.")

    # Resize BGR frame to working resolution.
    small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # MediaPipe expects RGB, not BGR.
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    return rgb
