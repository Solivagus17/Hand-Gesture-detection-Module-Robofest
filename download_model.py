# download_model.py
# ─────────────────────────────────────────────────────────────────────────────
# One-time setup: downloads the MediaPipe HandLandmarker model file.
# Run this ONCE before running main.py for the first time.
#
# Usage:
#   python download_model.py
#
# The model (~29 MB) is saved to: models/hand_landmarker.task
# No internet connection is needed after this step (fully offline operation).
# ─────────────────────────────────────────────────────────────────────────────

import os
import urllib.request

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")

# Official MediaPipe model — float16 variant, works on CPU (Pi 5 + laptop).
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def download_model() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"[download_model] Model already exists: {MODEL_PATH}  ({size_mb:.1f} MB)")
        print("  Nothing to do.  Delete the file and re-run to force re-download.")
        return

    print(f"[download_model] Downloading HandLandmarker model (~29 MB)...")
    print(f"  URL:  {MODEL_URL}")
    print(f"  Dest: {MODEL_PATH}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            filled = int(pct // 2)
            bar = "#" * filled + "-" * (50 - filled)
            print(f"\r  [{bar}] {pct:5.1f}%  ({downloaded/1e6:.1f}/{total_size/1e6:.1f} MB)",
                  end="", flush=True)

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=_progress)
        print()  # newline after progress bar
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"\n[OK] Downloaded successfully: {MODEL_PATH}  ({size_mb:.1f} MB)")
        print("  You can now run: python main.py")
    except Exception as e:
        # Clean up partial download
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        print(f"\n[FAIL] Download failed: {e}")
        print("  Check your internet connection and try again.")
        raise


if __name__ == "__main__":
    download_model()
