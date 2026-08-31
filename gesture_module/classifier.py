# gesture_module/classifier.py
# ─────────────────────────────────────────────────────────────────────────────
# Pure geometric gesture classifier.  Stateless — no ML model, no training data.
# All thresholds come from config.py and are independently tunable.
#
# Decision hierarchy (evaluated top-to-bottom, first match wins):
#
#   1. POINTING check (index clearly higher than other tips, index extended)
#        → "forward"
#        Uses INDEX_DOMINANCE (image-space height difference) rather than
#        others_curl — more robust when palm faces camera (2D curl formula
#        underestimates curl for palm-facing poses due to foreshortening).
#
#   2. FIST check (all four fingers clearly curled)
#        → "pause"
#
#   3. Ambiguous mid-curl zone → "none"
#
#   4. All fingers extended — check hand orientation:
#        dorsal-facing + fingers together  → "scan_right"
#        palmar-facing + fingers spread    → "scan_left"
#        else                              → "none"
# ─────────────────────────────────────────────────────────────────────────────

import math
import numpy as np
from .landmark_extractor import HandResult, LM, Landmark2D, LandmarkWorld
from . import config

# ── Gesture label constants ───────────────────────────────────────────────────

GESTURE_NONE        = "none"
GESTURE_FORWARD     = "forward"
GESTURE_PAUSE       = "pause"
GESTURE_SCAN_RIGHT  = "scan_right"
GESTURE_SCAN_LEFT   = "scan_left"

ALL_GESTURES = [GESTURE_NONE, GESTURE_FORWARD, GESTURE_PAUSE,
                GESTURE_SCAN_RIGHT, GESTURE_SCAN_LEFT]


# ── Per-finger joint definitions: (MCP_idx, PIP_idx, TIP_idx) ────────────────
# Index 0 = index finger, 1 = middle, 2 = ring, 3 = pinky.

_FINGER_JOINTS: list[tuple[int, int, int]] = [
    (LM.INDEX_MCP,  LM.INDEX_PIP,  LM.INDEX_TIP),   # 0 — index
    (LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_TIP),  # 1 — middle
    (LM.RING_MCP,   LM.RING_PIP,   LM.RING_TIP),    # 2 — ring
    (LM.PINKY_MCP,  LM.PINKY_PIP,  LM.PINKY_TIP),   # 3 — pinky
]

_THUMB_JOINTS = (LM.THUMB_MCP, LM.THUMB_IP, LM.THUMB_TIP)

# Adjacent fingertip pairs for spread calculation
_ADJACENT_TIP_PAIRS: list[tuple[int, int]] = [
    (LM.INDEX_TIP,  LM.MIDDLE_TIP),
    (LM.MIDDLE_TIP, LM.RING_TIP),
    (LM.RING_TIP,   LM.PINKY_TIP),
]


# ── Utility ───────────────────────────────────────────────────────────────────

def _dist2(a: Landmark2D, b: Landmark2D) -> float:
    """Euclidean distance between two 2D normalized landmarks (x, y only)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _as_vec3(lm: LandmarkWorld) -> np.ndarray:
    return np.array([lm.x, lm.y, lm.z], dtype=float)


# ── Feature computations ──────────────────────────────────────────────────────

def _compute_finger_curl(
    lm2d: list[Landmark2D], mcp_i: int, pip_i: int, tip_i: int
) -> float:
    """
    Curl ratio for one finger using 2D normalized landmarks.

    Formula:
        d_tip_mcp   = distance(TIP, MCP)             # actual folded distance
        d_straight  = distance(MCP, PIP) + distance(PIP, TIP)  # max straight length
        curl        = 1.0 - (d_tip_mcp / d_straight)

    Returns float in [0, 1]:  0 = fully extended,  1 = fully curled.
    """
    mcp = lm2d[mcp_i]; pip = lm2d[pip_i]; tip = lm2d[tip_i]
    d_tip_mcp  = _dist2(tip, mcp)
    d_straight = _dist2(mcp, pip) + _dist2(pip, tip)
    if d_straight < 1e-6:
        return 0.0
    return max(0.0, min(1.0, 1.0 - d_tip_mcp / d_straight))


def _compute_index_dominance(lm2d: list[Landmark2D]) -> float:
    """
    How much higher the INDEX tip is above the mean of the other three fingertips,
    normalised by wrist-to-middle-MCP distance (hand scale).

    This is the PRIMARY signal for the "forward" (pointing) gesture.
    It is computed purely in 2D image-space Y-coordinates and works at any
    palm orientation — unlike the curl ratio which underestimates curl when
    the palm directly faces the camera (perspective foreshortening).

        dominance = (mean_y(MIDDLE_TIP, RING_TIP, PINKY_TIP) - INDEX_TIP.y)
                    / hand_scale

    In image coords: y=0 at top, y=1 at bottom.
    Positive → index tip is ABOVE other tips → pointing up (forward gesture).
    Near-zero or negative → all tips at similar height → open hand.

    Expected ranges:
        Pointing (index up, others curled/low):  ≈ 0.6 – 2.0
        Open palm (all fingers extended flat):   ≈ -0.2 – 0.3
        Fist (all curled):                       ≈ -0.1 – 0.2 (not applicable, caught earlier)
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
    """Thumb curl ratio (secondary tiebreaker; less reliable due to thumb's DOF)."""
    mcp, ip, tip = _THUMB_JOINTS
    return _compute_finger_curl(lm2d, mcp, ip, tip)


def _compute_spread_score(lm2d: list[Landmark2D]) -> float:
    """
    Normalized mean adjacent-fingertip distance.
    Divided by wrist–middle-MCP distance for scale invariance.
    Small = fingers together, large = fingers spread.
    """
    hand_scale = _dist2(lm2d[LM.WRIST], lm2d[LM.MIDDLE_MCP])
    if hand_scale < 1e-6:
        return 0.0
    distances = [_dist2(lm2d[a], lm2d[b]) for a, b in _ADJACENT_TIP_PAIRS]
    return (sum(distances) / len(distances)) / hand_scale


def _compute_palm_normal_z(lm_world: list[LandmarkWorld], handedness: str) -> float:
    """
    Z-component of the palm normal vector, sign-corrected for handedness.

        v1 = INDEX_MCP - WRIST
        v2 = PINKY_MCP - WRIST
        normal = cross(v1, v2)  → z > 0 means palm faces camera (right hand)

    Multiplied by handedness_sign so both hands give:
        positive  → palmar toward camera
        negative  → dorsal toward camera
    """
    wrist     = _as_vec3(lm_world[LM.WRIST])
    index_mcp = _as_vec3(lm_world[LM.INDEX_MCP])
    pinky_mcp = _as_vec3(lm_world[LM.PINKY_MCP])
    normal    = np.cross(index_mcp - wrist, pinky_mcp - wrist)
    mag       = np.linalg.norm(normal)
    if mag < 1e-8:
        return 0.0
    normal_z        = float(normal[2] / mag)
    handedness_sign = +1.0 if handedness == "Right" else -1.0
    return normal_z * handedness_sign


def _compute_index_tip_direction_y(lm2d: list[Landmark2D]) -> float:
    """Y of INDEX tip relative to wrist. Negative = pointing up (display only)."""
    return lm2d[LM.INDEX_TIP].y - lm2d[LM.WRIST].y


def _compute_fingertip_direction_y(lm2d: list[Landmark2D]) -> float:
    """Mean of all four fingertip Y positions relative to wrist (display/debug only)."""
    tip_ys = [lm2d[tip_i].y for _, _, tip_i in _FINGER_JOINTS]
    return sum(tip_ys) / len(tip_ys) - lm2d[LM.WRIST].y


# ── Main classifier ───────────────────────────────────────────────────────────

class GestureClassifier:
    """
    Stateless geometric gesture classifier.

    Usage:
        clf = GestureClassifier()
        gesture, features = clf.classify(hand_result)
    """

    def classify(self, hand_result: HandResult) -> tuple[str, dict]:
        """
        Classify one HandResult into a gesture string.

        Returns:
            (gesture_str, features_dict)

            features_dict keys:
                avg_curl          float   — mean curl of 4 fingers
                index_curl        float   — index finger curl specifically
                others_curl       float   — mean curl of middle/ring/pinky
                thumb_curl        float   — thumb curl (secondary)
                spread_score      float   — normalised adjacent tip distance
                palm_normal_z     float   — sign-corrected palm orientation
                index_tip_dir_y   float   — index tip Y relative to wrist
                tip_dir_y         float   — all-finger mean tip Y (display)
                handedness        str
                per_finger_curl   list[float]  — [index, middle, ring, pinky]
        """
        lm2d   = hand_result.landmarks_2d
        lm_wld = hand_result.landmarks_world
        hnd    = hand_result.handedness

        # ── Compute all features ───────────────────────────────────────────────
        per_finger = [
            _compute_finger_curl(lm2d, mcp, pip, tip)
            for mcp, pip, tip in _FINGER_JOINTS
        ]
        index_curl      = per_finger[0]                       # index only
        others_curl     = sum(per_finger[1:]) / 3             # middle+ring+pinky (display)

        avg_curl          = sum(per_finger) / 4
        thumb_curl        = _compute_thumb_curl(lm2d)
        spread_score      = _compute_spread_score(lm2d)
        palm_normal_z     = _compute_palm_normal_z(lm_wld, hnd)
        index_tip_dir_y   = _compute_index_tip_direction_y(lm2d)
        tip_dir_y         = _compute_fingertip_direction_y(lm2d)
        index_dominance   = _compute_index_dominance(lm2d)

        features = {
            "avg_curl":         avg_curl,
            "index_curl":       index_curl,
            "others_curl":      others_curl,       # display only
            "index_dominance":  index_dominance,   # PRIMARY forward signal
            "thumb_curl":       thumb_curl,
            "spread_score":     spread_score,
            "palm_normal_z":    palm_normal_z,
            "index_tip_dir_y":  index_tip_dir_y,
            "tip_dir_y":        tip_dir_y,
            "handedness":       hnd,
            "per_finger_curl":  per_finger,
        }

        # ══════════════════════════════════════════════════════════════════════
        # DECISION TREE
        # ══════════════════════════════════════════════════════════════════════

        # ── Step 1 ─ POINTING (forward) ───────────────────────────────────────
        # CONDITIONS:
        #   a) Index finger is clearly extended (low curl ratio)
        #   b) Index tip is significantly HIGHER in the image than the other
        #      three fingertips (index_dominance).  This replaces the old
        #      "others_curl" check which fails when the palm faces the camera
        #      (2D perspective makes curled fingers look extended).
        #
        # index_dominance = (mean Y of middle/ring/pinky tips - index tip Y)
        #                   / hand_scale
        # Positive → index tip is above other tips → only index is pointing up.
        # Works at any palm angle — purely image-space geometry.
        if (
            index_curl      < config.INDEX_POINT_THRESHOLD
            and index_dominance > config.INDEX_DOMINANCE_THRESHOLD
        ):
            return GESTURE_FORWARD, features

        # ── Step 2 ─ FIST (pause) ────────────────────────────────────────────
        # All four fingers clearly curled.
        # Threshold lowered to 0.50 (was 0.60) because real fists frequently
        # don't reach 0.60 in the 2D curl formula — perspective foreshortening
        # of a knuckle-toward-camera fist compresses TIP→MCP distance less
        # than a side-view fist would.
        if avg_curl > config.CURL_FIST_THRESHOLD:
            return GESTURE_PAUSE, features

        # ── Step 3 ─ Ambiguous mid-curl guard ────────────────────────────────
        # Protects scan_right / scan_left from being triggered by a sloppy fist
        # or a half-open hand.  Falls to "none" in the dead-zone between
        # CURL_OPEN_THRESHOLD and CURL_FIST_THRESHOLD.
        if avg_curl > config.CURL_OPEN_THRESHOLD:
            return GESTURE_NONE, features

        # ── Step 4 ─ All fingers extended → check orientation ─────────────────

        # 4a — Dorsal-facing → scan_right
        if palm_normal_z < -config.DORSAL_THRESHOLD:
            if spread_score < config.SPREAD_SCANRIGHT:
                return GESTURE_SCAN_RIGHT, features
            return GESTURE_NONE, features

        # 4b — Palmar-facing → scan_left (spread fingers)
        if palm_normal_z > config.PALMAR_THRESHOLD:
            if spread_score > config.SPREAD_SCANLEFT:
                return GESTURE_SCAN_LEFT, features
            return GESTURE_NONE, features   # palmar + bunched = ambiguous (old "forward")

        # ── Step 5 ─ Profile/edge angle → none ───────────────────────────────
        return GESTURE_NONE, features
