# Hand Gesture Recognition Module — Robofest Gujarat 6.0

Real-time hand gesture detection pipeline for autonomous drone control, built for **Robofest Gujarat 6.0**. Recognises four discrete commands from a webcam or Luxonis OAK-D Lite feed at 29–30 fps using MediaPipe's Hand Landmarker (Tasks API) and a purely geometric, training-free classifier.

---

## Gestures

| Gesture | Command | Description |
|---------|---------|-------------|
| Index finger pointing up | `forward` | Move drone forward |
| Closed fist | `pause` | Hold / stop |
| Dorsal hand, fingers together | `scan_right` | Scan sweep right |
| Palmar hand, fingers spread | `scan_left` | Scan sweep left |

---

## Demo

### SCAN_RIGHT — dorsal hand, fingers together
![SCAN_RIGHT gesture](docs/scan_right.png)

### PAUSE — closed fist
![PAUSE gesture](docs/pause.png)

### FORWARD — index finger pointing up
![FORWARD gesture](docs/forward.png)

### SCAN_LEFT — palmar hand, fingers spread
![SCAN_LEFT gesture](docs/scan_left.png)

---

## Architecture

```
Camera feed
    │
    ▼
CameraCapture          capture.py        OpenCV VideoCapture wrapper
    │
    ▼ raw BGR frame (1280×720)
preprocess()           preprocessor.py   Resize → 320×320 RGB, flip
    │
    ▼ RGB ndarray (320×320)
LandmarkExtractor      landmark_extractor.py   MediaPipe HandLandmarker (Tasks API)
    │                                           21 × (x, y, z) normalized 2D +
    │                                           21 × (x, y, z) world-space 3D landmarks
    ▼
GestureClassifier      classifier.py     Stateless geometric decision tree
    │                                    No ML model, no training data
    ▼ raw gesture string
TemporalSmoother       smoother.py       N-frame all-agree buffer
    │                                    prevents single-frame false triggers
    ▼ confirmed gesture string
on_gesture_confirmed()  main.py          Edge-triggered callback
                                         Wire drone commands here
```

---

## Classifier — Decision Tree

The classifier is **purely geometric** — no neural net, no training, no dataset. All decisions operate on 21 hand landmarks per frame.

```
1. FORWARD (pointing)
      index_curl < INDEX_POINT_THRESHOLD (0.45)
      AND index_dominance > INDEX_DOMINANCE_THRESHOLD (0.60)
      → "forward"

2. PAUSE (fist)
      avg_curl > CURL_FIST_THRESHOLD (0.50)
      → "pause"

3. Ambiguous mid-curl dead-zone
      avg_curl > CURL_OPEN_THRESHOLD (0.35)
      → "none"   (prevents scan gestures triggering from sloppy fists)

4. All fingers extended — check palm orientation
      palm_normal_z < -DORSAL_THRESHOLD (-0.20) AND spread < SPREAD_SCANRIGHT (0.30)
      → "scan_right"

      palm_normal_z > +PALMAR_THRESHOLD (+0.20) AND spread > SPREAD_SCANLEFT (0.22)
      → "scan_left"

5. Profile / edge angle
      → "none"
```

### Feature Definitions

| Feature | Formula | Role |
|---------|---------|------|
| `finger_curl` | `1 - dist(TIP, MCP) / (dist(MCP,PIP) + dist(PIP,TIP))` | Per-finger curl ratio ∈ [0,1]. 0=extended, 1=fully curled |
| `avg_curl` | mean of 4 fingers' curl | Global hand closure |
| `index_dominance` | `(mean_y(middle/ring/pinky tips) − index_tip_y) / hand_scale` | How much higher the index tip is vs the others. Primary forward signal |
| `spread_score` | `mean(adjacent tip distances) / hand_scale` | Finger spread, scale-invariant |
| `palm_normal_z` | `cross(INDEX_MCP − WRIST, PINKY_MCP − WRIST).z`, sign-corrected for handedness | Palm orientation: +ve = palmar toward camera, −ve = dorsal |

> **Why `index_dominance` instead of `others_curl` for FORWARD?**  
> When the palm directly faces the camera, perspective foreshortening compresses the TIP→MCP distance of curled fingers — making them appear extended in the 2D curl formula. `index_dominance` is computed purely in image-space Y coordinates so it is pose-invariant.

---

## Temporal Smoother

The `TemporalSmoother` uses a **circular buffer of length N** (default `N=10`). A gesture is only *confirmed* when **every entry in the buffer is identical**. This is stricter than a majority vote — deliberately so, since competition context favours late-but-correct over fast-but-noisy.

```
Latency:
  Laptop                 ~30 fps,  N=10  →  ~0.33 s to confirm
  Raspberry Pi Zero 2 W  ~12 fps,  N=8   →  ~0.67 s to confirm
```

Adjust `SMOOTHING_WINDOW_N` in `config.py`.

---

## Module Reference

```
hand gesture- ROBOFEST/
├── main.py                      Entry point, pipeline loop, gesture callback
├── debug_viz.py                 OpenCV overlay — landmarks, features, gesture label
├── download_model.py            One-time model downloader (MediaPipe HandLandmarker)
├── collect_samples.py           Feature CSV collector for threshold analysis
├── requirements.txt
├── models/
│   └── hand_landmarker.task     MediaPipe float16 model (download separately)
└── gesture_module/
    ├── __init__.py
    ├── config.py                Single source of truth for all thresholds + params
    ├── capture.py               OpenCV VideoCapture wrapper
    ├── preprocessor.py          Resize + colour-convert frames
    ├── landmark_extractor.py    MediaPipe Tasks API wrapper, HandResult dataclass
    ├── classifier.py            Stateless geometric gesture classifier
    └── smoother.py              N-frame all-agree temporal smoother
```

---

## Setup

### Requirements

```
Python >= 3.10
mediapipe >= 0.10.0
opencv-python >= 4.8.0
numpy >= 1.24.0
```

```bash
pip install -r requirements.txt
```

### Download the MediaPipe model (one-time)

```bash
python download_model.py
```

Downloads `models/hand_landmarker.task` (~7.5 MB, float16). After this step no internet is needed.

### Run

```bash
# Debug mode (with landmark overlay, feature values, FPS)
python main.py

# Competition mode — no overlay, saves ~20% CPU
python main.py --no-debug

# Specify camera index
python main.py --source 1
```

---

## Configuration

All tunable parameters live in [`gesture_module/config.py`](gesture_module/config.py). No other file needs to be edited for threshold tuning.

| Parameter | Default | Effect |
|-----------|---------|--------|
| `CAMERA_SOURCE` | `0` | OpenCV camera index or device path |
| `CAMERA_WIDTH/HEIGHT` | `1280×720` | Capture resolution |
| `WORKING_WIDTH/HEIGHT` | `320×320` | MediaPipe inference resolution |
| `MAX_HANDS` | `1` | Number of hands to track |
| `MIN_DETECTION_CONFIDENCE` | `0.6` | MediaPipe detection threshold |
| `MIN_TRACKING_CONFIDENCE` | `0.5` | MediaPipe tracking threshold |
| `SMOOTHING_WINDOW_N` | `10` | Consecutive frames to confirm a gesture |
| `FRAME_SKIP` | `1` | Run MediaPipe every Nth frame (set to 2 on Raspberry Pi Zero 2 W) |
| `INDEX_POINT_THRESHOLD` | `0.45` | Max index curl to count as extended |
| `INDEX_DOMINANCE_THRESHOLD` | `0.60` | Min index height dominance for FORWARD |
| `CURL_FIST_THRESHOLD` | `0.50` | Min avg curl to classify as PAUSE |
| `CURL_OPEN_THRESHOLD` | `0.35` | Max avg curl before scan gestures are checked |
| `PALMAR_THRESHOLD` | `0.20` | Min palm_normal_z for palmar-facing |
| `DORSAL_THRESHOLD` | `0.20` | Min palm_normal_z magnitude for dorsal-facing |
| `SPREAD_SCANRIGHT` | `0.30` | Max spread for SCAN_RIGHT (fingers together) |
| `SPREAD_SCANLEFT` | `0.22` | Min spread for SCAN_LEFT (fingers spread) |

---

## Integrating Drone Control

`on_gesture_confirmed()` in `main.py` is the only function you need to modify. It fires once per gesture **transition** (edge-triggered, not every frame).

```python
def on_gesture_confirmed(gesture: str) -> None:
    if gesture == "forward":
        drone.move_forward()
    elif gesture == "pause":
        drone.hover()
    elif gesture == "scan_right":
        drone.rotate_right()
    elif gesture == "scan_left":
        drone.rotate_left()
```

---

## Raspberry Pi Zero 2 W Notes

- Set `WORKING_WIDTH/HEIGHT` to `256×256` for ~18–20 fps.
- Set `FRAME_SKIP = 2` to halve MediaPipe CPU usage while keeping display smooth.
- Use `--no-debug` to save ~20% CPU.
- Set `CAMERA_SOURCE = '/dev/video0'` for Luxonis OAK-D Lite / USB camera, or a GStreamer pipeline string for CSI.
- Adjust `SMOOTHING_WINDOW_N` down to `6–8` to compensate for lower fps confirmation latency.
