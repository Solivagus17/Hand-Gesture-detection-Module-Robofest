"""
Main Application & Gesture Execution Pipeline
=============================================

Pipeline Entry Point for Robofest Gujarat 6.0 Hand Gesture Recognition.
Orchestrates end-to-end processing:
    Camera Capture -> Preprocessing -> Landmark Extraction ->
    Geometric Classification -> Temporal Smoothing -> Flight Command Dispatch ->
    Debug Telemetry Overlay.

Usage:
    $ python main.py              # Debug mode with OpenCV graphical overlay
    $ python main.py --no-debug   # Headless / lightweight mode for edge deployment
    $ python main.py --source 1   # Target specific camera device or URI
"""

import argparse
import time
import cv2

from gesture_module import config
from gesture_module.capture import CameraCapture
from gesture_module.classifier import GestureClassifier, GESTURE_NONE
from gesture_module.landmark_extractor import LandmarkExtractor
from gesture_module.preprocessor import preprocess
from gesture_module.smoother import TemporalSmoother

# =============================================================================
# 1. Flight Control & Gesture Callback
# =============================================================================

def on_gesture_confirmed(gesture: str) -> None:
    """
    Edge-triggered callback executed upon confirmed state transitions.

    Integrate autonomous drone flight-control commands here (e.g. MAVLink / DroneKit).

    Args:
        gesture: Confirmed command label ('forward' | 'pause' | 'scan_right' | 'scan_left' | 'none').
    """
    timestamp = time.strftime("%H:%M:%S")
    if gesture == GESTURE_NONE:
        print(f"[{timestamp}] ▸ COMMAND: [none] — awaiting gesture")
    else:
        print(f"[{timestamp}] ▸ COMMAND: *** {gesture.upper()} ***")


# =============================================================================
# 2. Pipeline Execution Loop
# =============================================================================

def run_pipeline(debug: bool, camera_source: int | str) -> None:
    """
    Execute main synchronous frame acquisition, inference, and smoothing loop.

    Args:
        debug:         Enable OpenCV graphical visualization and telemetry overlay.
        camera_source: Camera device index, node path, or GStreamer pipeline string.
    """
    # -------------------------------------------------------------------------
    # Component Initialization
    # -------------------------------------------------------------------------
    camera = CameraCapture(
        source=camera_source,
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
    )
    extractor = LandmarkExtractor(
        model_path=config.MODEL_PATH,
        max_hands=config.MAX_HANDS,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    classifier = GestureClassifier()
    smoother = TemporalSmoother(window_size=config.SMOOTHING_WINDOW_N)

    # Lazy-import visualization utilities only when debug mode is enabled
    if debug:
        import debug_viz

    # -------------------------------------------------------------------------
    # Stream Setup & Logging
    # -------------------------------------------------------------------------
    camera.open()
    print(
        f"\n[main] Pipeline ready.  DEBUG_MODE={debug}  "
        f"working_res={config.WORKING_WIDTH}×{config.WORKING_HEIGHT}  "
        f"smooth_N={config.SMOOTHING_WINDOW_N}\n"
        f"       Press Q (or Esc) in the display window to quit.\n"
    )

    # Telemetry and state trackers
    fps_start = time.perf_counter()
    fps_count = 0
    fps_display = 0.0

    prev_confirmed = GESTURE_NONE
    frame_index = 0

    # Retained state across skipped frames
    hand_results: list = []
    raw_gesture: str = GESTURE_NONE
    features: dict | None = None

    try:
        while True:
            # -----------------------------------------------------------------
            # Step 1: Ingest Frame
            # -----------------------------------------------------------------
            raw_frame = camera.read_frame()
            if raw_frame is None:
                print("[main] Camera returned None — retrying...")
                time.sleep(0.05)
                continue

            frame_index += 1

            # -----------------------------------------------------------------
            # Step 2: Frame-Skip Optimization (for Raspberry Pi Zero 2 W)
            # -----------------------------------------------------------------
            run_mp = (frame_index % config.FRAME_SKIP == 0)

            if run_mp:
                # Preprocess: Downscale and convert BGR -> RGB
                rgb_small = preprocess(
                    raw_frame,
                    config.WORKING_WIDTH,
                    config.WORKING_HEIGHT,
                )

                # Landmark Extraction: Detect 21 keypoints via MediaPipe Tasks API
                hand_results = extractor.extract(rgb_small)

                # Classification: Geometric decision tree evaluation
                if hand_results:
                    raw_gesture, features = classifier.classify(hand_results[0])
                else:
                    raw_gesture = GESTURE_NONE
                    features = None

                # Smoothing: Push raw classification to consensus buffer
                smoother.update(raw_gesture)

            confirmed_gesture = smoother.confirmed_gesture

            # -----------------------------------------------------------------
            # Step 3: Edge-Triggered Callback Dispatch
            # -----------------------------------------------------------------
            if confirmed_gesture != prev_confirmed:
                on_gesture_confirmed(confirmed_gesture)
                prev_confirmed = confirmed_gesture

            # -----------------------------------------------------------------
            # Step 4: Performance Metric Computation
            # -----------------------------------------------------------------
            fps_count += 1
            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count = 0
                fps_start = time.perf_counter()

            # -----------------------------------------------------------------
            # Step 5: Visual Feedback & Telemetry Overlay
            # -----------------------------------------------------------------
            if debug:
                display = raw_frame.copy()
                display = debug_viz.draw_debug(
                    display_frame=display,
                    hand_results=hand_results if run_mp and hand_results else [],
                    raw_gesture=raw_gesture if run_mp else "skip",
                    confirmed_gesture=confirmed_gesture,
                    features=features if run_mp else None,
                    streak=smoother.streak,
                    window_size=config.SMOOTHING_WINDOW_N,
                    fps=fps_display,
                )
                cv2.imshow("Gesture Recognition | Robofest Gujarat 6.0", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or Escape key
                    break
            else:
                # Yield execution slice in headless mode
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user (Ctrl+C).")

    finally:
        # -----------------------------------------------------------------
        # Resource Teardown & Graceful Shutdown
        # -----------------------------------------------------------------
        camera.release()
        extractor.close()
        if debug:
            cv2.destroyAllWindows()
        print("[main] Pipeline shut down cleanly.")


# =============================================================================
# 3. Command-Line Interface
# =============================================================================

def _parse_args() -> argparse.Namespace:
    """Parse command-line configuration flags."""
    parser = argparse.ArgumentParser(
        description="Robofest Gujarat 6.0 — Hand Gesture Recognition Pipeline"
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable debug visualization overlay (production / Raspberry Pi Zero 2 W mode).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help=(
            "Camera source: integer index (0, 1) or path string. "
            "Defaults to CAMERA_SOURCE in config.py."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Resolve video source priority (CLI overrides config)
    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source
    else:
        source = config.CAMERA_SOURCE

    # Resolve debug display mode
    debug_mode = config.DEBUG_MODE and not args.no_debug

    run_pipeline(debug=debug_mode, camera_source=source)
