"""
Camera Capture Abstraction
==========================

Provides a robust abstraction layer over OpenCV's VideoCapture interface,
supporting USB webcams, Luxonis OAK-D Lite video streams, V4L2 device nodes,
and hardware-accelerated GStreamer pipelines.
"""

from typing import Optional
import cv2
import numpy as np


class CameraCapture:
    """
    Video capture wrapper providing safe lifecycle and frame acquisition.

    Attributes:
        _source (int | str): Camera index or device URI / GStreamer pipeline string.
        _width (int): Requested frame capture width.
        _height (int): Requested frame capture height.
        _cap (cv2.VideoCapture | None): Internal OpenCV capture handle.

    Usage:
        >>> cam = CameraCapture(source=0, width=1280, height=720)
        >>> cam.open()
        >>> frame = cam.read_frame()  # Returns BGR np.ndarray or None
        >>> cam.release()

    Hardware Integration Notes:
        - Luxonis OAK-D Lite: When operating in UVC / color-out mode, access via
          device node (e.g., '/dev/video0') or index 0/1.
        - Raspberry Pi Zero 2 W: For CSI camera streams via libcamera, pass a
          GStreamer pipeline string (e.g. 'libcamerasrc ! video/x-raw,width=640,height=480 ! ...')
          and select cv2.CAP_GSTREAMER backend in open().
    """

    def __init__(self, source: int | str, width: int, height: int) -> None:
        """
        Initialize the camera capture configuration.

        Args:
            source: Camera device index (int) or file/pipeline path (str).
            width:  Requested capture width in pixels.
            height: Requested capture height in pixels.
        """
        self._source = source
        self._width = width
        self._height = height
        self._cap: Optional[cv2.VideoCapture] = None

    # =========================================================================
    # Lifecycle Management
    # =========================================================================

    def open(self, backend: int = cv2.CAP_ANY) -> None:
        """
        Initialize and open the video capture stream.

        Args:
            backend: OpenCV capture backend flag. Defaults to cv2.CAP_ANY.
                     Options include cv2.CAP_GSTREAMER (for CSI/pipelines) and
                     cv2.CAP_V4L2 (for Linux V4L2 devices / USB cameras).

        Raises:
            RuntimeError: If the video source cannot be opened or accessed.
        """
        self._cap = cv2.VideoCapture(self._source, backend)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"[CameraCapture] Cannot open camera source: {self._source!r}. "
                "Check CAMERA_SOURCE in config.py."
            )

        # Request native stream resolution. If unsupported by the hardware,
        # the camera driver defaults to nearest mode; preprocessor ensures consistency.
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
        """Release camera resources and close active stream handles."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_open(self) -> bool:
        """
        Check whether the capture device is currently active and open.

        Returns:
            bool: True if open and operational, False otherwise.
        """
        return self._cap is not None and self._cap.isOpened()

    # =========================================================================
    # Frame Acquisition
    # =========================================================================

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Acquire the latest raw frame from the video stream.

        Returns:
            np.ndarray | None: BGR image frame (H x W x 3) with dtype uint8,
                               or None if acquisition failed or stream ended.
        """
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    # =========================================================================
    # Context Manager Protocol
    # =========================================================================

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

