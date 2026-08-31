"""
Sample Data Collection & Threshold Calibration Utility
======================================================

Records synchronized raw video footage (.avi) alongside frame-by-frame geometric
feature telemetry logs (.csv) for each gesture class.

Enables empirical distribution analysis (e.g. histograms, box plots) to calibrate
and fine-tune decision boundaries in `gesture_module/config.py`.

Usage:
    $ python collect_samples.py                    # Interactive selection prompt
    $ python collect_samples.py --gesture forward  # Record specific gesture class
    $ python collect_samples.py --all              # Step through all 4 classes in sequence
"""

import argparse
import csv
import os
import time
from typing import Optional
import cv2

from gesture_module import config
from gesture_module.capture import CameraCapture
from gesture_module.classifier import (
    GESTURE_FORWARD,
    GESTURE_NONE,
    GESTURE_PAUSE,
    GESTURE_SCAN_LEFT,
    GESTURE_SCAN_RIGHT,
    GestureClassifier,
)
from gesture_module.landmark_extractor import LandmarkExtractor
from gesture_module.preprocessor import preprocess

# =============================================================================
# 1. Target Gesture Classes & Calibration Guidance
# =============================================================================

ALL_GESTURE_CLASSES: list[str] = [
    GESTURE_FORWARD,
    GESTURE_PAUSE,
    GESTURE_SCAN_RIGHT,
    GESTURE_SCAN_LEFT,
]

# Guidance prompts for boundary and stress testing during data collection
AMBIGUOUS_HINTS: dict[str, str] = {
    GESTURE_FORWARD:    "Stress-test: Bunched fingers horizontal / angled (non-vertical)",
    GESTURE_PAUSE:      "Stress-test: Semi-curled fist, thumb protruding outward",
    GESTURE_SCAN_RIGHT: "Stress-test: Dorsal orientation with slight inter-finger gap",
    GESTURE_SCAN_LEFT:  "Stress-test: Palmar orientation with narrow finger spread",
}

# Output storage directory
SAMPLES_DIR: str = os.path.join(os.path.dirname(__file__), "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)


# =============================================================================
# 2. Recording & Calibration Engine
# =============================================================================

def collect_one_gesture(
    gesture_name: str,
    duration_sec: float = 10.0,
    countdown_sec: int = 3,
) -> None:
    """
    Record video samples and log geometric features for a specific gesture class.

    Executes a visual preparation countdown, acquires camera frames, extracts landmarks,
    evaluates classification metrics, and exports synchronized video and CSV logs.

    Args:
        gesture_name:  Ground-truth label string for the target gesture class.
        duration_sec:  Recording duration in seconds following countdown completion.
        countdown_sec: Preparation duration in seconds prior to recording.
    """
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(SAMPLES_DIR, f"features_{gesture_name}_{timestamp_str}.csv")
    video_path = os.path.join(SAMPLES_DIR, f"{gesture_name}_{timestamp_str}.avi")

    print(f"\n{'─' * 60}")
    print(f"  GESTURE CLASS: {gesture_name.upper()}")
    print(f"  {AMBIGUOUS_HINTS.get(gesture_name, '')}")
    print(f"  Recording for {duration_sec:.1f}s. Video: {video_path}")
    print(f"  Feature CSV:  {csv_path}")
    print(f"{'─' * 60}")

    camera = CameraCapture(config.CAMERA_SOURCE, config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
    extractor = LandmarkExtractor(
        model_path=config.MODEL_PATH,
        max_hands=config.MAX_HANDS,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    classifier = GestureClassifier()
    camera.open()

    # Video container configuration
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(
        video_path,
        fourcc,
        20.0,
        (config.CAMERA_WIDTH, config.CAMERA_HEIGHT),
    )

    csv_rows: list[dict] = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    try:
        start_wall = time.perf_counter()
        recording = False
        rec_start: Optional[float] = None

        while True:
            frame = camera.read_frame()
            if frame is None:
                continue

            elapsed = time.perf_counter() - start_wall
            display = frame.copy()

            if elapsed < countdown_sec:
                # -------------------------------------------------------------
                # Phase 1: Countdown & Positioning
                # -------------------------------------------------------------
                remaining = countdown_sec - int(elapsed)
                cv2.putText(
                    display, f"GET READY: {gesture_name.upper()}", (30, 60),
                    font, 1.0, (0, 220, 255), 2, cv2.LINE_AA
                )
                cv2.putText(
                    display, str(remaining), (30, 130),
                    font, 3.0, (0, 255, 0), 4, cv2.LINE_AA
                )
                cv2.putText(
                    display, AMBIGUOUS_HINTS.get(gesture_name, ""),
                    (30, display.shape[0] - 30),
                    font, 0.5, (200, 200, 200), 1, cv2.LINE_AA
                )
            else:
                # -------------------------------------------------------------
                # Phase 2: Active Data Acquisition & Logging
                # -------------------------------------------------------------
                if not recording:
                    recording = True
                    rec_start = time.perf_counter()

                assert rec_start is not None
                rec_elapsed = time.perf_counter() - rec_start
                if rec_elapsed > duration_sec:
                    break

                # Frame preprocessing and landmark extraction
                rgb_small = preprocess(frame, config.WORKING_WIDTH, config.WORKING_HEIGHT)
                hand_results = extractor.extract(rgb_small)

                raw_gesture = GESTURE_NONE
                features: dict = {}

                if hand_results:
                    raw_gesture, features = classifier.classify(hand_results[0])

                # Assemble structured telemetry row for CSV serialization
                row = {
                    "frame":         int(rec_elapsed * 20),
                    "label":         gesture_name,
                    "classified":    raw_gesture,
                    "avg_curl":      features.get("avg_curl", ""),
                    "thumb_curl":    features.get("thumb_curl", ""),
                    "spread_score":  features.get("spread_score", ""),
                    "palm_normal_z": features.get("palm_normal_z", ""),
                    "tip_dir_y":     features.get("tip_dir_y", ""),
                }
                csv_rows.append(row)

                # Persist raw frame to video recording
                writer.write(frame)

                # Render live monitoring overlays
                match_colour = (0, 220, 0) if raw_gesture == gesture_name else (0, 80, 220)
                cv2.putText(
                    display, f"RECORDING: {gesture_name.upper()}", (30, 40),
                    font, 0.9, (0, 255, 255), 2, cv2.LINE_AA
                )
                cv2.putText(
                    display,
                    f"Classified: {raw_gesture}  ({rec_elapsed:.1f}/{duration_sec:.1f}s)",
                    (30, 80), font, 0.65, match_colour, 1, cv2.LINE_AA
                )

                # Render numeric features list
                if features:
                    y = 120
                    for k, v in features.items():
                        if k == "per_finger_curl":
                            continue
                        val_str = f"{v:.3f}" if isinstance(v, float) else f"{v}"
                        cv2.putText(
                            display, f"{k}: {val_str}",
                            (30, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA
                        )
                        y += 18

            cv2.imshow(f"Collecting: {gesture_name}", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    finally:
        camera.release()
        extractor.close()
        writer.release()
        cv2.destroyAllWindows()

    # Export feature data to disk
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(csv_rows)

        correct = sum(1 for r in csv_rows if r["classified"] == gesture_name)
        accuracy = 100.0 * correct / len(csv_rows)
        print(f"\n  Saved {len(csv_rows)} frame logs to CSV.")
        print(f"  Classifier accuracy on this sample run: {correct}/{len(csv_rows)} ({accuracy:.1f}%)")

    print(f"  Completed dataset collection for: {gesture_name}.\n")


# =============================================================================
# 3. Command-Line Interface
# =============================================================================

def main() -> None:
    """Parse CLI arguments and run sample collection workflows."""
    parser = argparse.ArgumentParser(
        description="Gesture sample collection and threshold validation utility."
    )
    parser.add_argument(
        "--gesture",
        type=str,
        default=None,
        choices=ALL_GESTURE_CLASSES,
        help="Target single gesture class to record.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Record all 4 gesture classes sequentially.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Recording duration per gesture class in seconds (default: 10.0).",
    )
    args = parser.parse_args()

    if args.all:
        for g in ALL_GESTURE_CLASSES:
            input(f"\nPress Enter when ready to record '{g.upper()}'...")
            collect_one_gesture(g, duration_sec=args.duration)
        print("\n✓ All gesture classes collected. Review files in the samples/ directory.")
    elif args.gesture:
        collect_one_gesture(args.gesture, duration_sec=args.duration)
    else:
        print("Available gesture classes:", ", ".join(ALL_GESTURE_CLASSES))
        print("Run with --all to collect all classes, or --gesture <name> for an individual class.")
        print("Example: python collect_samples.py --all --duration 15")


if __name__ == "__main__":
    main()
