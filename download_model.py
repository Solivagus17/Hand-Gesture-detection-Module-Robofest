"""
Model Asset Downloader
======================

One-time setup utility to download the official MediaPipe HandLandmarker task
bundle (~29 MB, float16 precision).

Once downloaded to `models/hand_landmarker.task`, the recognition pipeline
operates completely offline without requiring an internet connection.

Usage:
    $ python download_model.py
"""

import os
import urllib.request

# =============================================================================
# 1. Path & Download URL Definitions
# =============================================================================

MODEL_DIR: str = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH: str = os.path.join(MODEL_DIR, "hand_landmarker.task")

# Official Google MediaPipe HandLandmarker float16 model (CPU-compatible on laptops and Raspberry Pi Zero 2 W)
MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


# =============================================================================
# 2. Downloader Function
# =============================================================================

def download_model() -> None:
    """
    Download the MediaPipe HandLandmarker model file with a live progress indicator.

    Creates the destination directory if missing, validates existing assets,
    and cleans up incomplete downloads upon network failure.

    Raises:
        Exception: If download fails due to network error or filesystem permissions.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"[download_model] Model already exists: {MODEL_PATH}  ({size_mb:.1f} MB)")
        print("  Nothing to do. Delete the file and re-run to force re-download.")
        return

    print("[download_model] Downloading HandLandmarker model (~29 MB)...")
    print(f"  URL:  {MODEL_URL}")
    print(f"  Dest: {MODEL_PATH}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        """Render command-line ASCII progress bar during HTTP transfer."""
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            filled = int(pct // 2)
            bar = "#" * filled + "-" * (50 - filled)
            print(
                f"\r  [{bar}] {pct:5.1f}%  ({downloaded/1e6:.1f}/{total_size/1e6:.1f} MB)",
                end="",
                flush=True,
            )

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=_progress)
        print()  # Flush newline after progress bar completion
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"\n[OK] Downloaded successfully: {MODEL_PATH}  ({size_mb:.1f} MB)")
        print("  You can now run: python main.py")
    except Exception as e:
        # Remove corrupted partial download on abort/failure
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        print(f"\n[FAIL] Download failed: {e}")
        print("  Check your internet connection and try again.")
        raise


if __name__ == "__main__":
    download_model()
