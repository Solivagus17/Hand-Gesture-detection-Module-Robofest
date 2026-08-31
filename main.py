# main.py
# ─────────────────────────────────────────────────────────────────────────────
# Entry point for the hand gesture recognition pipeline.
# Wires together: camera → preprocessor → landmark extractor →
#                 classifier → smoother → callback → debug viz
#
# Usage:
#   python main.py              # runs with DEBUG_MODE from config.py (True)
#   python main.py --no-debug   # force disable debug overlay (competition mode)
#   python main.py --source 1   # use camera index 1
#
# To integrate flight control, replace or extend on_gesture_confirmed().
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import time
import cv2

from gesture_module import config
from gesture_module.capture import CameraCapture
from gesture_module.preprocessor import preprocess
from gesture_module.landmark_extractor import LandmarkExtractor
from gesture_module.classifier import GestureClassifier, GESTURE_NONE
from gesture_module.smoother import TemporalSmoother


# ── Gesture Command Callback ──────────────────────────────────────────────────

def on_gesture_confirmed(gesture: str) -> None:
    """
    Called once every time a gesture transitions to a NEW confirmed state.
    Wire your drone flight-control logic here.

    Args:
        gesture: One of 'forward' | 'pause' | 'scan_right' | 'scan_left' | 'none'
    """
    # ── Replace this with your actual drone command dispatch ──────────────────
    timestamp = time.strftime("%H:%M:%S")
    if gesture == GESTURE_NONE:
        print(f"[{timestamp}] ▸ COMMAND: [none] — awaiting gesture")
    else:
        print(f"[{timestamp}] ▸ COMMAND: *** {gesture.upper()} ***")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(debug: bool, camera_source: int | str) -> None:
    """
    Main capture-classify-output loop.

    Args:
        debug:         True to show the debug visualization window.
        camera_source: Camera index or path (overrides config if provided).
    """
    # ── Module setup ──────────────────────────────────────────────────────────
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
    smoother   = TemporalSmoother(window_size=config.SMOOTHING_WINDOW_N)

    # Lazy import of debug viz — only loaded when needed
    if debug:
        import debug_viz

    # ── Open camera ───────────────────────────────────────────────────────────
    camera.open()
    print(
        f"\n[main] Pipeline ready.  DEBUG_MODE={debug}  "
        f"working_res={config.WORKING_WIDTH}×{config.WORKING_HEIGHT}  "
        f"smooth_N={config.SMOOTHING_WINDOW_N}\n"
        f"       Press Q (or Esc) in the display window to quit.\n"
    )

    # ── FPS tracking ──────────────────────────────────────────────────────────
    fps_start    = time.perf_counter()
    fps_count    = 0
    fps_display  = 0.0

    # ── State tracking (for callback edge-detection) ──────────────────────────
    prev_confirmed = GESTURE_NONE
    frame_index    = 0
    # Persist last inference results across skipped frames for display
    hand_results: list = []
    raw_gesture: str   = GESTURE_NONE
    features: dict | None = None

    try:
        while True:
            # ── Read frame ────────────────────────────────────────────────────
            raw_frame = camera.read_frame()
            if raw_frame is None:
                print("[main] Camera returned None — retrying...")
                time.sleep(0.05)
                continue

            frame_index += 1

            # ── Frame-skip optimization (Pi 5) ────────────────────────────────
            # On frame_index % FRAME_SKIP != 0 we skip MediaPipe but still
            # display the last result — keeps display smooth, saves CPU.
            run_mp = (frame_index % config.FRAME_SKIP == 0)

            if run_mp:
                # ── Preprocess ────────────────────────────────────────────────
                rgb_small = preprocess(
                    raw_frame,
                    config.WORKING_WIDTH,
                    config.WORKING_HEIGHT,
                )

                # ── Landmark extraction ───────────────────────────────────────
                hand_results = extractor.extract(rgb_small)

                # ── Classify ──────────────────────────────────────────────────
                if hand_results:
                    # Use the first (highest-confidence) detected hand.
                    raw_gesture, features = classifier.classify(hand_results[0])
                else:
                    raw_gesture = GESTURE_NONE
                    features    = None

                # ── Temporal smoothing ────────────────────────────────────────
                smoother.update(raw_gesture)
            else:
                # Re-use last frame's result — do NOT call smoother.update
                # so the streak/buffer reflect only real inference frames.
                pass

            confirmed_gesture = smoother.confirmed_gesture

            # ── Callback (edge-triggered) ─────────────────────────────────────
            # Fire only on transition to avoid flooding the callback every frame.
            if confirmed_gesture != prev_confirmed:
                on_gesture_confirmed(confirmed_gesture)
                prev_confirmed = confirmed_gesture

            # ── FPS calculation ───────────────────────────────────────────────
            fps_count += 1
            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count   = 0
                fps_start   = time.perf_counter()

            # ── Debug visualization ───────────────────────────────────────────
            if debug:
                # Draw on the full-resolution frame for clarity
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
                if key in (ord("q"), ord("Q"), 27):   # Q or Esc
                    break
            else:
                # Non-debug mode: yield CPU briefly
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user (Ctrl+C).")

    finally:
        # ── Cleanup ───────────────────────────────────────────────────────────
        camera.release()
        extractor.close()
        if debug:
            cv2.destroyAllWindows()
        print("[main] Pipeline shut down cleanly.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Robofest Gujarat 6.0 — Hand Gesture Recognition Pipeline"
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable debug visualization overlay (production / Pi 5 mode).",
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

    # Resolve camera source: CLI arg overrides config
    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source
    else:
        source = config.CAMERA_SOURCE

    # Resolve debug mode: --no-debug overrides config
    debug_mode = config.DEBUG_MODE and not args.no_debug

    run_pipeline(debug=debug_mode, camera_source=source)
