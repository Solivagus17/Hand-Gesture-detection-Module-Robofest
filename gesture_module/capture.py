# gesture_module/capture.py
# ─────────────────────────────────────────────────────────────────────────────
# Camera abstraction layer.
# Swap CAMERA_SOURCE in config.py (0, 1, '/dev/video0', GStreamer string, etc.)
# without touching any other module.
# ─────────────────────────────────────────────────────────────────────────────

import cv2
from typing import Optional
import numpy as np


class CameraCapture:
    """
    Thin wrapper around cv2.VideoCapture.

    Usage:
        cam = CameraCapture(source=0, width=1280, height=720)
        cam.open()
        frame = cam.read_frame()   # returns BGR ndarray or None
        cam.release()

    Pi 5 note:
        If using a CSI camera via libcamera, pass a GStreamer pipeline string:
            source = (
                "libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1 "
                "! videoconvert ! appsink"
            )
        Set cv2.CAP_GSTREAMER as the backend in open().
    """

    def __init__(self, source: int | str, width: int, height: int) -> None:
        """
        Args:
            source: Camera index (int) or device path / pipeline (str).
            width:  Requested capture width in pixels.
            height: Requested capture height in pixels.
        """
        self._source = source
        self._width = width
        self._height = height
        self._cap: Optional[cv2.VideoCapture] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self, backend: int = cv2.CAP_ANY) -> None:
        """
        Open the camera.  Raises RuntimeError if the camera cannot be opened.

        Args:
            backend: OpenCV backend flag.
                     cv2.CAP_ANY  (default) — let OpenCV choose.
                     cv2.CAP_GSTREAMER       — force GStreamer (Pi 5 CSI).
                     cv2.CAP_V4L2            — force V4L2 (Pi 5 USB).
        """
        self._cap = cv2.VideoCapture(self._source, backend)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"[CameraCapture] Cannot open camera source: {self._source!r}. "
                "Check CAMERA_SOURCE in config.py."
            )
        # Request the native resolution.  The camera may silently return a
        # different resolution if it does not support the requested one —
        # the preprocessor's downscale step handles the mismatch regardless.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(
            f"[CameraCapture] Opened source={self._source!r}  "
            f"requested={self._width}×{self._height}  "
            f"actual={actual_w}×{actual_h}"
        )

    def release(self) -> None:
        """Release the camera and free resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_open(self) -> bool:
        """Return True if the camera is currently open."""
        return self._cap is not None and self._cap.isOpened()

    # ── Frame Reading ─────────────────────────────────────────────────────────

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read the next frame from the camera.

        Returns:
            BGR ndarray (H × W × 3) on success, or None on failure / end of stream.
        """
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    # ── Context Manager Support ───────────────────────────────────────────────

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()
