"""
Gesture Recognition Module
==========================

Provides real-time hand gesture recognition for autonomous drone control.
Exposes top-level pipeline abstractions including camera capture, frame
preprocessing, landmark extraction via MediaPipe Tasks API, geometric
gesture classification, and temporal smoothing.

Example:
    >>> from gesture_module import (
    ...     CameraCapture,
    ...     preprocess,
    ...     LandmarkExtractor,
    ...     GestureClassifier,
    ...     TemporalSmoother,
    ...     config,
    ... )
"""

from .capture import CameraCapture
from .preprocessor import preprocess
from .landmark_extractor import LandmarkExtractor
from .classifier import GestureClassifier
from .smoother import TemporalSmoother
from . import config

__all__ = [
    "CameraCapture",
    "preprocess",
    "LandmarkExtractor",
    "GestureClassifier",
    "TemporalSmoother",
    "config",
]

