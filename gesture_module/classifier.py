"""
Geometric Gesture Classifier
============================

Implements a deterministic, training-free, stateless geometric decision tree
for real-time hand gesture recognition.

Evaluates 21 keypoint spatial relationships across 2D image coordinates and
3D metric world vectors to identify drone control commands without neural
network inference latency or dataset overfitting.

Decision Hierarchy (Evaluated sequentially; first matching condition wins):
    1. POINTING Check:
       High index elevation dominance combined with low index curl -> "forward".
    2. FIST Check:
       High average curl across all four primary fingers -> "pause".
    3. Ambiguous Mid-Curl Guard:
       Dead-zone suppression between open and fist states -> "none".
    4. Extended Hand Orientation & Spread Check:
       - Dorsal palm normal + low fingertip spread -> "scan_right".
       - Palmar palm normal + high fingertip spread -> "scan_left".
    5. Fallback Default:
       Profile/edge angles or unclassified configurations -> "none".
"""

import math
import numpy as np

from . import config
from .landmark_extractor import HandResult, LM, Landmark2D, LandmarkWorld

# =============================================================================
# 1. Gesture Class Constants
# =============================================================================

GESTURE_NONE: str        = "none"
GESTURE_FORWARD: str     = "forward"
GESTURE_PAUSE: str       = "pause"
GESTURE_SCAN_RIGHT: str  = "scan_right"
GESTURE_SCAN_LEFT: str   = "scan_left"

ALL_GESTURES: list[str] = [
    GESTURE_NONE,
    GESTURE_FORWARD,
    GESTURE_PAUSE,
    GESTURE_SCAN_RIGHT,
    GESTURE_SCAN_LEFT,
]

# =============================================================================
# 2. Landmark Index Groups & Connectivity
# =============================================================================

# Per-finger kinematic joint triplets: (MCP, PIP, TIP)
_FINGER_JOINTS: list[tuple[int, int, int]] = [
    (LM.INDEX_MCP,  LM.INDEX_PIP,  LM.INDEX_TIP),   # Index finger (0)
    (LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_TIP),  # Middle finger (1)
    (LM.RING_MCP,   LM.RING_PIP,   LM.RING_TIP),    # Ring finger (2)
    (LM.PINKY_MCP,  LM.PINKY_PIP,  LM.PINKY_TIP),   # Pinky finger (3)
]

# Thumb kinematic joint triplet: (MCP, IP, TIP)
_THUMB_JOINTS: tuple[int, int, int] = (LM.THUMB_MCP, LM.THUMB_IP, LM.THUMB_TIP)

# Adjacent fingertip index pairs for spread score calculation
_ADJACENT_TIP_PAIRS: list[tuple[int, int]] = [
    (LM.INDEX_TIP,  LM.MIDDLE_TIP),
    (LM.MIDDLE_TIP, LM.RING_TIP),
    (LM.RING_TIP,   LM.PINKY_TIP),
]

# =============================================================================
# 3. Geometric & Mathematical Helper Functions
# =============================================================================

def _dist2(a: Landmark2D, b: Landmark2D) -> float:
    """
    Calculate 2D Euclidean distance between two screen-space landmarks.

    Args:
        a (Landmark2D): First point.
        b (Landmark2D): Second point.

    Returns:
        float: Euclidean distance in normalized coordinate space.
    """
    return math.hypot(a.x - b.x, a.y - b.y)


def _as_vec3(lm: LandmarkWorld) -> np.ndarray:
    """
    Convert a LandmarkWorld instance into a 3D NumPy array.

    Args:
        lm (LandmarkWorld): 3D metric landmark.

    Returns:
        np.ndarray: Array of shape (3,) with dtype float.
    """
    return np.array([lm.x, lm.y, lm.z], dtype=float)


def _compute_finger_curl(
    lm2d: list[Landmark2D],
    mcp_i: int,
    pip_i: int,
    tip_i: int,
) -> float:
    """
    Compute finger curl ratio based on TIP-to-MCP segment folding.

    Formula:
        d_tip_mcp   = dist(TIP, MCP)
        d_straight  = dist(MCP, PIP) + dist(PIP, TIP)
        curl_ratio  = 1.0 - (d_tip_mcp / d_straight)

    Args:
        lm2d:  List of 21 normalized 2D landmarks.
        mcp_i: Index of Metacarpophalangeal (MCP) joint.
        pip_i: Index of Proximal Interphalangeal (PIP) joint.
        tip_i: Index of Fingertip landmark.

    Returns:
        float: Curl ratio in range [0.0, 1.0] (0.0 = fully extended, 1.0 = fully curled).
    """
    mcp = lm2d[mcp_i]
    pip = lm2d[pip_i]
    tip = lm2d[tip_i]

    d_tip_mcp = _dist2(tip, mcp)
    d_straight = _dist2(mcp, pip) + _dist2(pip, tip)

    if d_straight < 1e-6:
        return 0.0
    return max(0.0, min(1.0, 1.0 - d_tip_mcp / d_straight))


def _compute_index_dominance(lm2d: list[Landmark2D]) -> float:
    """
    Calculate relative vertical height advantage of index tip over other fingertips.

    Normalized by hand scale (wrist-to-middle-MCP distance) for scale invariance:
        dominance = (mean_y(MIDDLE_TIP, RING_TIP, PINKY_TIP) - INDEX_TIP.y) / hand_scale

    Rationale:
        In screen coordinates (y=0 at top), positive dominance signifies that the
        index tip is substantially higher than other fingers. This metric is pose-invariant
        and immune to 2D foreshortening that degrades curl estimation when the palm
        directly faces the camera.

    Args:
        lm2d: List of 21 normalized 2D landmarks.

    Returns:
        float: Normalized height dominance metric (typically > 0.60 for pointing gestures).
    """
    hand_scale = _dist2(lm2d[LM.WRIST], lm2d[LM.MIDDLE_MCP])
    if hand_scale < 1e-6:
        return 0.0

    mean_other_y = (
        lm2d[LM.MIDDLE_TIP].y
        + lm2d[LM.RING_TIP].y
        + lm2d[LM.PINKY_TIP].y
    ) / 3.0

    return (mean_other_y - lm2d[LM.INDEX_TIP].y) / hand_scale


def _compute_thumb_curl(lm2d: list[Landmark2D]) -> float:
    """
    Compute thumb curl ratio using thumb joint triplet.

    Args:
        lm2d: List of 21 normalized 2D landmarks.

    Returns:
        float: Curl ratio in range [0.0, 1.0].
    """
    mcp, ip, tip = _THUMB_JOINTS
    return _compute_finger_curl(lm2d, mcp, ip, tip)


def _compute_spread_score(lm2d: list[Landmark2D]) -> float:
    """
    Compute normalized mean adjacent fingertip spread distance.

    Args:
        lm2d: List of 21 normalized 2D landmarks.

    Returns:
        float: Scale-invariant spread score. Lower values indicate closed/parallel
               fingers; higher values indicate splayed fingers.
    """
    hand_scale = _dist2(lm2d[LM.WRIST], lm2d[LM.MIDDLE_MCP])
    if hand_scale < 1e-6:
        return 0.0

    distances = [_dist2(lm2d[a], lm2d[b]) for a, b in _ADJACENT_TIP_PAIRS]
    return (sum(distances) / len(distances)) / hand_scale


def _compute_palm_normal_z(lm_world: list[LandmarkWorld], handedness: str) -> float:
    """
    Compute Z-component of palm normal unit vector corrected for handedness parity.

    Calculates cross product of palm spanning vectors:
        v1 = INDEX_MCP - WRIST
        v2 = PINKY_MCP - WRIST
        normal = cross(v1, v2)

    Sign correction guarantees:
        - positive (+): Palmar surface facing toward camera sensor.
        - negative (-): Dorsal surface facing toward camera sensor.

    Args:
        lm_world:   List of 21 3D metric landmarks.
        handedness: Handedness label ('Left' or 'Right').

    Returns:
        float: Unit-normalized signed Z component of palm normal vector.
    """
    wrist = _as_vec3(lm_world[LM.WRIST])
    index_mcp = _as_vec3(lm_world[LM.INDEX_MCP])
    pinky_mcp = _as_vec3(lm_world[LM.PINKY_MCP])

    normal = np.cross(index_mcp - wrist, pinky_mcp - wrist)
    mag = np.linalg.norm(normal)
    if mag < 1e-8:
        return 0.0

    normal_z = float(normal[2] / mag)
    handedness_sign = +1.0 if handedness == "Right" else -1.0
    return normal_z * handedness_sign


def _compute_index_tip_direction_y(lm2d: list[Landmark2D]) -> float:
    """
    Compute Y-offset of index tip relative to wrist (negative indicates upward).

    Args:
        lm2d: List of 21 normalized 2D landmarks.

    Returns:
        float: Relative vertical displacement.
    """
    return lm2d[LM.INDEX_TIP].y - lm2d[LM.WRIST].y


def _compute_fingertip_direction_y(lm2d: list[Landmark2D]) -> float:
    """
    Compute mean vertical displacement of all four primary fingertips relative to wrist.

    Args:
        lm2d: List of 21 normalized 2D landmarks.

    Returns:
        float: Mean relative vertical displacement.
    """
    tip_ys = [lm2d[tip_i].y for _, _, tip_i in _FINGER_JOINTS]
    return (sum(tip_ys) / len(tip_ys)) - lm2d[LM.WRIST].y


# =============================================================================
# 4. Gesture Classifier Engine
# =============================================================================

class GestureClassifier:
    """
    Stateless geometric decision-tree classifier for hand gestures.

    Usage:
        >>> clf = GestureClassifier()
        >>> gesture_name, telemetry = clf.classify(hand_result)
    """

    def classify(self, hand_result: HandResult) -> tuple[str, dict]:
        """
        Classify a detected hand's landmarks into a discrete drone control gesture.

        Args:
            hand_result (HandResult): Hand landmark container with 2D/3D coordinates.

        Returns:
            tuple[str, dict]:
                - gesture: Classified gesture identifier string ('forward', 'pause',
                  'scan_right', 'scan_left', or 'none').
                - features: Dictionary of computed geometric telemetry features.
        """
        lm2d = hand_result.landmarks_2d
        lm_wld = hand_result.landmarks_world
        hnd = hand_result.handedness

        # ---------------------------------------------------------------------
        # Feature Extraction
        # ---------------------------------------------------------------------
        per_finger = [
            _compute_finger_curl(lm2d, mcp, pip, tip)
            for mcp, pip, tip in _FINGER_JOINTS
        ]
        index_curl = per_finger[0]
        others_curl = sum(per_finger[1:]) / 3.0

        avg_curl = sum(per_finger) / 4.0
        thumb_curl = _compute_thumb_curl(lm2d)
        spread_score = _compute_spread_score(lm2d)
        palm_normal_z = _compute_palm_normal_z(lm_wld, hnd)
        index_tip_dir_y = _compute_index_tip_direction_y(lm2d)
        tip_dir_y = _compute_fingertip_direction_y(lm2d)
        index_dominance = _compute_index_dominance(lm2d)

        features = {
            "avg_curl":         avg_curl,
            "index_curl":       index_curl,
            "others_curl":      others_curl,
            "index_dominance":  index_dominance,
            "thumb_curl":       thumb_curl,
            "spread_score":     spread_score,
            "palm_normal_z":    palm_normal_z,
            "index_tip_dir_y":  index_tip_dir_y,
            "tip_dir_y":        tip_dir_y,
            "handedness":       hnd,
            "per_finger_curl":  per_finger,
        }

        # ---------------------------------------------------------------------
        # Decision Tree Evaluation
        # ---------------------------------------------------------------------

        # Step 1: POINTING Gesture (Forward)
        # Conditions: Index is extended AND index tip significantly exceeds other tips in elevation.
        if (
            index_curl < config.INDEX_POINT_THRESHOLD
            and index_dominance > config.INDEX_DOMINANCE_THRESHOLD
        ):
            return GESTURE_FORWARD, features

        # Dismiss all non-forward gestures when ONLY_FORWARD is enabled,
        # keeping the remaining branches intact in code.
        if config.ONLY_FORWARD:
            return GESTURE_NONE, features

        # Step 2: CLOSED FIST Gesture (Pause)
        # Conditions: High mean curl across all primary fingers.
        if avg_curl > config.CURL_FIST_THRESHOLD:
            return GESTURE_PAUSE, features

        # Step 3: Ambiguity Dead-Zone Suppression
        # Suppress partial-curls / transitions between fist and open configurations.
        if avg_curl > config.CURL_OPEN_THRESHOLD:
            return GESTURE_NONE, features

        # Step 4: Open Hand Orientation & Finger Spread
        # 4a: Dorsal orientation (back of hand toward camera) + fingers held together -> SCAN_RIGHT
        if palm_normal_z < -config.DORSAL_THRESHOLD:
            if spread_score < config.SPREAD_SCANRIGHT:
                return GESTURE_SCAN_RIGHT, features
            return GESTURE_NONE, features

        # 4b: Palmar orientation (palm facing camera) + fingers spread wide -> SCAN_LEFT
        if palm_normal_z > config.PALMAR_THRESHOLD:
            if spread_score > config.SPREAD_SCANLEFT:
                return GESTURE_SCAN_LEFT, features
            return GESTURE_NONE, features

        # Step 5: Default Fallback for Edge/Profile Alignments
        return GESTURE_NONE, features
