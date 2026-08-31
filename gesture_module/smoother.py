"""
Temporal Smoothing & Gesture Confirmation
=========================================

Implements an N-frame circular consensus buffer to filter transient classification
noise, hand movement jitter, and brief landmark detection glitches.

Ensures strict consensus confirmation before emitting commands to autonomous drone
flight-control callbacks.
"""

from collections import deque
from .classifier import GESTURE_NONE


class TemporalSmoother:
    """
    Circular consensus buffer confirming gestures only upon strict N-frame agreement.

    Attributes:
        _window_size (int): Required consecutive identical frames (N).
        _buffer (deque[str]): Fixed-capacity FIFO history buffer.
        _confirmed (str): Current stable confirmed gesture state.
        _streak (int): Count of consecutive frames matching current raw gesture.

    Design Rationale (Strict Agreement vs. Majority Vote):
        In autonomous drone control, false positive triggers are catastrophic (e.g.
        an erroneous 'pause' or 'scan' during forward flight). Requiring 100% agreement
        over N frames prioritizes correctness over raw reaction speed.

    Latency Tradeoffs:
        - Host Laptop (~30 fps, N=10): ~0.33s confirmation latency.
        - Raspberry Pi Zero 2 W (~12 fps, N=8): ~0.67s confirmation latency.

    Usage:
        >>> smoother = TemporalSmoother(window_size=10)
        >>> smoother.update("forward")
        >>> confirmed = smoother.confirmed_gesture  # Returns "forward" or "none"
    """

    def __init__(self, window_size: int) -> None:
        """
        Initialize the temporal smoother buffer.

        Args:
            window_size: Required number of consecutive matching frames (N >= 1).

        Raises:
            ValueError: If window_size is less than 1.
        """
        if window_size < 1:
            raise ValueError(f"[TemporalSmoother] window_size must be >= 1, got {window_size}")

        self._window_size: int = window_size
        self._buffer: deque[str] = deque(maxlen=window_size)
        self._confirmed: str = GESTURE_NONE
        self._streak: int = 0

    def update(self, gesture: str) -> None:
        """
        Push the latest per-frame raw classification into the smoothing pipeline.

        Maintains an internal streak counter for O(1) time complexity updates
        without iterating over the deque history.

        Args:
            gesture: Raw gesture string for current frame ('forward', 'pause', etc.).
        """
        # Step 1: Update consecutive gesture streak counter
        if self._buffer and self._buffer[-1] == gesture:
            self._streak += 1
        else:
            self._streak = 1  # Reset streak counter on gesture transition

        # Step 2: Append to circular buffer
        self._buffer.append(gesture)

        # Step 3: Evaluate consensus condition
        # Confirm gesture only when buffer is full AND every frame is identical
        if len(self._buffer) == self._window_size and self._streak >= self._window_size:
            self._confirmed = gesture
        else:
            self._confirmed = GESTURE_NONE

    @property
    def confirmed_gesture(self) -> str:
        """
        Retrieve the temporally smoothed and confirmed gesture label.

        Returns:
            str: Confirmed gesture identifier if stable for N frames, otherwise 'none'.
        """
        return self._confirmed

    @property
    def streak(self) -> int:
        """
        Retrieve current consecutive frame count for the active gesture stream.

        Returns:
            int: Consecutive frame streak length.
        """
        return self._streak

    @property
    def buffer_fill(self) -> int:
        """
        Retrieve number of active history samples currently held in buffer.

        Returns:
            int: Current buffer occupancy (0 to window_size).
        """
        return len(self._buffer)

    def reset(self) -> None:
        """Clear all buffer history and reset confirmed state to GESTURE_NONE."""
        self._buffer.clear()
        self._confirmed = GESTURE_NONE
        self._streak = 0
