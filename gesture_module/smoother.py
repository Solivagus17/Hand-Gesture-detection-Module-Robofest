# gesture_module/smoother.py
# ─────────────────────────────────────────────────────────────────────────────
# Temporal smoothing — confirms a gesture only after N consecutive identical
# classifications.  Prevents jitter and single-frame false triggers.
# ─────────────────────────────────────────────────────────────────────────────

from collections import deque
from .classifier import GESTURE_NONE


class TemporalSmoother:
    """
    Circular buffer that confirms a gesture only when all N recent frames agree.

    Usage:
        smoother = TemporalSmoother(window_size=10)
        smoother.update("forward")
        confirmed = smoother.confirmed_gesture  # 'forward' or 'none'

    Why all-agree rather than majority-vote?
        Competition context: we prefer late-but-correct over fast-but-noisy.
        A single stray frame of "pause" in a "forward" run should NOT trigger
        a pause command.  All-agree is strict but appropriate here.

    Latency note (assuming process-every-frame):
        Laptop at ~30 fps  + N=10  → ~0.33 s to confirm
        Pi 5   at ~12 fps  + N=8   → ~0.67 s to confirm
        Adjust SMOOTHING_WINDOW_N in config.py for your acceptable lag.
    """

    def __init__(self, window_size: int) -> None:
        """
        Args:
            window_size: Number of consecutive identical frames required to
                         confirm a gesture (N).  Must be >= 1.
        """
        if window_size < 1:
            raise ValueError(f"[TemporalSmoother] window_size must be >= 1, got {window_size}")
        self._window_size = window_size
        # Deque automatically discards oldest entries when full
        self._buffer: deque[str] = deque(maxlen=window_size)
        self._confirmed: str = GESTURE_NONE
        self._streak: int = 0   # current consecutive-same-gesture run length

    def update(self, gesture: str) -> None:
        """
        Add one frame's classification to the buffer.

        Internally tracks a streak count for efficiency — O(1) per update
        without scanning the whole deque.

        Args:
            gesture: Raw gesture string for this frame ('forward', 'none', etc.)
        """
        # Update streak counter
        if self._buffer and self._buffer[-1] == gesture:
            self._streak += 1
        else:
            self._streak = 1   # reset on any change

        self._buffer.append(gesture)

        # Confirm only when:
        #   (a) buffer is full (we have enough history), AND
        #   (b) every entry in the buffer matches the current gesture
        if len(self._buffer) == self._window_size and self._streak >= self._window_size:
            self._confirmed = gesture
        else:
            self._confirmed = GESTURE_NONE

    @property
    def confirmed_gesture(self) -> str:
        """
        The confirmed gesture after temporal filtering.

        Returns:
            The gesture string if stable for N frames, otherwise 'none'.
        """
        return self._confirmed

    @property
    def streak(self) -> int:
        """Current consecutive-frame run length of the most recent gesture."""
        return self._streak

    @property
    def buffer_fill(self) -> int:
        """How many frames are currently in the buffer (0 to window_size)."""
        return len(self._buffer)

    def reset(self) -> None:
        """Clear the buffer and reset confirmation state."""
        self._buffer.clear()
        self._confirmed = GESTURE_NONE
        self._streak = 0
