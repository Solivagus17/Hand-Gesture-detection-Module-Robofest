"""
Frame Preprocessing Pipeline
============================

Implements frame normalization, spatial downscaling, and color-space conversion.
Converts raw camera BGR frames to standardized working-resolution RGB tensors
optimized for MediaPipe HandLandmarker inference.
"""

import cv2
import numpy as np


def preprocess(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """
    Downscale a raw BGR camera frame to working resolution and convert to RGB.

    Uses area-based resampling (`cv2.INTER_AREA`), which pixel-averages the source
    neighborhood to minimize aliasing artifacts and high-frequency edge noise,
    yielding superior landmark tracking stability compared to linear interpolation.

    Args:
        frame:    Raw BGR ndarray (H x W x 3) acquired from camera feed.
        target_w: Target width in pixels (e.g., 320 or 256).
        target_h: Target height in pixels (e.g., 320 or 256).

    Returns:
        np.ndarray: Preprocessed RGB image of shape (target_h, target_w, 3) with
                    dtype uint8, ready for MediaPipe inference.

    Raises:
        ValueError: If input frame is None or contains empty dimensions.

    Hardware Note (Raspberry Pi Zero 2 W):
        OpenCV's native C-accelerated resize execution completes in <1 ms and is
        negligible compared to neural network inference. Retaining this step ensures
        consistent coordinate normalization regardless of the upstream camera device.
    """
    if frame is None or frame.size == 0:
        raise ValueError("[preprocessor] Received empty or None frame.")

    # Step 1: Spatial downsampling to uniform working resolution
    small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Step 2: Convert color space from OpenCV BGR to MediaPipe standard RGB
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    return rgb

