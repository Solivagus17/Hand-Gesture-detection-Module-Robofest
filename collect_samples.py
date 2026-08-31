# collect_samples.py
# ─────────────────────────────────────────────────────────────────────────────
# Validation sample collection utility.
# Records video clips of each gesture class and dumps computed feature values
# to a CSV file.  Use the CSV to inspect feature distributions and tune
# thresholds in config.py.
#
# Usage:
#   python collect_samples.py                    # interactive mode
#   python collect_samples.py --gesture forward  # collect one class directly
#   python collect_samples.py --all              # step through all 4 classes
#
# Output:
#   samples/<gesture>_<timestamp>.avi   — raw video clip
#   samples/features_<timestamp>.csv    — frame-by-frame feature log
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import csv
import os
import time
import cv2

from gesture_module import config
from gesture_module.capture import CameraCapture
from gesture_module.preprocessor import preprocess
from gesture_module.landmark_extractor import LandmarkExtractor
from gesture_module.classifier import (
    GestureClassifier, GESTURE_NONE,
    GESTURE_FORWARD, GESTURE_PAUSE, GESTURE_SCAN_RIGHT, GESTURE_SCAN_LEFT
)

ALL_GESTURE_CLASSES = [GESTURE_FORWARD, GESTURE_PAUSE, GESTURE_SCAN_RIGHT, GESTURE_SCAN_LEFT]

# Also collect these AMBIGUOUS poses to stress-test thresholds:
AMBIGUOUS_HINTS = {
    GESTURE_FORWARD:    "Also try: bunched but horizontal (not pointing up)",
    GESTURE_PAUSE:      "Also try: half-curl, thumb out instead of wrapped",
    GESTURE_SCAN_RIGHT: "Also try: dorsal but fingers slightly spread",
    GESTURE_SCAN_LEFT:  "Also try: palm facing but fingers only half-spread",
}

# ── Output directory ──────────────────────────────────────────────────────────
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)


def collect_one_gesture(
    gesture_name: str,
    duration_sec: float = 10.0,
    countdown_sec: int = 3,
) -> None:
    """
    Collect feature data for one gesture class.

    Displays a live countdown, then records feature values frame-by-frame
    for `duration_sec` seconds.

    Args:
        gesture_name:  Label to assign to this recording.
        duration_sec:  How many seconds to record after countdown.
        countdown_sec: Countdown before recording starts.
    """
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    csv_path      = os.path.join(SAMPLES_DIR, f"features_{gesture_name}_{timestamp_str}.csv")
    video_path    = os.path.join(SAMPLES_DIR, f"{gesture_name}_{timestamp_str}.avi")

    print(f"\n{'─'*60}")
    print(f"  GESTURE: {gesture_name.upper()}")
    print(f"  {AMBIGUOUS_HINTS.get(gesture_name, '')}")
    print(f"  Recording for {duration_sec}s.  Video → {video_path}")
    print(f"  CSV    → {csv_path}")
    print(f"{'─'*60}")

    camera    = CameraCapture(config.CAMERA_SOURCE, config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
    extractor = LandmarkExtractor(
        max_hands=config.MAX_HANDS,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    classifier = GestureClassifier()
    camera.open()

    # VideoWriter for raw footage
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(video_path, fourcc, 20.0,
                             (config.CAMERA_WIDTH, config.CAMERA_HEIGHT))

    csv_rows: list[dict] = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    try:
        start_wall = time.perf_counter()
        recording  = False
        rec_start  = None

        while True:
            frame = camera.read_frame()
            if frame is None:
                continue

            elapsed = time.perf_counter() - start_wall
            display = frame.copy()

            if elapsed < countdown_sec:
                # Countdown phase
                remaining = countdown_sec - int(elapsed)
                cv2.putText(display, f"GET READY: {gesture_name.upper()}", (30, 60),
                            font, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(display, str(remaining), (30, 130),
                            font, 3.0, (0, 255, 0), 4, cv2.LINE_AA)
                cv2.putText(display,
                            AMBIGUOUS_HINTS.get(gesture_name, ""),
                            (30, display.shape[0] - 30),
                            font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            else:
                if not recording:
                    recording = True
                    rec_start = time.perf_counter()

                rec_elapsed = time.perf_counter() - rec_start
                if rec_elapsed > duration_sec:
                    break

                # Process frame
                rgb_small    = preprocess(frame, config.WORKING_WIDTH, config.WORKING_HEIGHT)
                hand_results = extractor.extract(rgb_small)

                raw_gesture = GESTURE_NONE
                features    = {}

                if hand_results:
                    raw_gesture, features = classifier.classify(hand_results[0])

                # Write to CSV
                row = {
                    "frame":        int(rec_elapsed * 20),
                    "label":        gesture_name,
                    "classified":   raw_gesture,
                    "avg_curl":     features.get("avg_curl",      ""),
                    "thumb_curl":   features.get("thumb_curl",    ""),
                    "spread_score": features.get("spread_score",  ""),
                    "palm_normal_z":features.get("palm_normal_z", ""),
                    "tip_dir_y":    features.get("tip_dir_y",     ""),
                }
                csv_rows.append(row)

                # Write raw video
                writer.write(frame)

                # Live overlay
                match_colour = (0, 220, 0) if raw_gesture == gesture_name else (0, 80, 220)
                cv2.putText(display, f"RECORDING: {gesture_name.upper()}", (30, 40),
                            font, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(display,
                            f"Classified: {raw_gesture}  ({rec_elapsed:.1f}/{duration_sec}s)",
                            (30, 80), font, 0.65, match_colour, 1, cv2.LINE_AA)

                # Feature text
                if features:
                    y = 120
                    for k, v in features.items():
                        if k == "per_finger_curl":
                            continue
                        cv2.putText(display, f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}",
                                    (30, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                        y += 18

            cv2.imshow(f"Collecting: {gesture_name}", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    finally:
        camera.release()
        extractor.close()
        writer.release()
        cv2.destroyAllWindows()

    # Write CSV
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(csv_rows)
        correct = sum(1 for r in csv_rows if r["classified"] == gesture_name)
        print(f"\n  Saved {len(csv_rows)} frames to CSV.")
        print(f"  Classifier accuracy on this clip: {correct}/{len(csv_rows)} "
              f"({100*correct/len(csv_rows):.1f}%)")
    print(f"  Done with {gesture_name}.\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gesture sample collector for threshold tuning."
    )
    parser.add_argument("--gesture", type=str, default=None,
                        choices=ALL_GESTURE_CLASSES,
                        help="Collect one specific gesture class.")
    parser.add_argument("--all", action="store_true",
                        help="Step through all 4 gesture classes.")
    parser.add_argument("--duration", type=float, default=10.0,
                        help="Recording duration per gesture in seconds (default 10).")
    args = parser.parse_args()

    if args.all:
        for g in ALL_GESTURE_CLASSES:
            input(f"\nPress Enter when ready to record '{g.upper()}'...")
            collect_one_gesture(g, duration_sec=args.duration)
        print("\n✓ All gestures collected.  Check the samples/ folder.")
    elif args.gesture:
        collect_one_gesture(args.gesture, duration_sec=args.duration)
    else:
        print("Available gestures:", ", ".join(ALL_GESTURE_CLASSES))
        print("Run with --all to collect all, or --gesture <name> for one.")
        print("Example: python collect_samples.py --all --duration 15")


if __name__ == "__main__":
    main()
