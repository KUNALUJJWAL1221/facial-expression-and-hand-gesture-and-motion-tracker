[README.md](https://github.com/user-attachments/files/29524069/README.md)
# 🖐️ Antigravity Holistic Motion Tracker

A real-time **hand gesture + facial expression recognition** system built with Python, OpenCV, and MediaPipe. Detects your hands and face simultaneously through a webcam, classifies gestures and expressions on every frame, and logs all state changes to a timestamped CSV file.

---

## ✨ Features

### 🖐️ Hand Tracking & Gesture Recognition
Tracks up to **2 hands** simultaneously with full 21-landmark skeleton rendering.

| Gesture | Description |
|---|---|
| **Open Palm** | All five fingers extended |
| **Fist** | All fingers curled |
| **Thumbs Up** | Thumb extended upward, others closed |
| **Thumbs Down** | Thumb extended downward, others closed |
| **Peace Sign** | Index + middle extended |
| **L-Sign** | Thumb + index extended (gun shape) |
| **Rock On** | Index + pinky extended |
| **OK Sign** | Thumb + index pinched, other 3 extended |
| **Middle Finger** | Middle finger extended, others closed |
| **Swipe Left/Right** | Fast horizontal wrist movement |
| **Wave** | Oscillating vertical movement |

### 😐 Facial Expression Recognition
Detects the **most prominent face** in frame and classifies it using geometric ratios computed from 478 Face Mesh landmarks — no ML model required, pure rule-based geometry.

| Expression | Key Signal |
|---|---|
| **Happy** | Lip corners raised (Smile Ratio > 0.038) |
| **Sad** | Lip corners pulled down (Smile Ratio < −0.038) |
| **Surprise** | Mouth open + eyebrows raised (MOR > 0.24, ER > 0.98) |
| **Shocked** | Extreme mouth opening + wide eyes (MOR > 0.45, EAR > 0.28) |
| **Angry** | Furrowed brows close together + squinted eyes (IBD < 0.16, EAR < 0.20) |
| **Normal** | Neutral resting face (all metrics within baseline) |

### 📊 CSV Logging
Every state change is written to `gesture_log.csv` with millisecond-precision timestamps:
```
Timestamp,Left_Gesture,Right_Gesture,Face_Expression
2026-07-01 00:42:20.139,Thumbs Up,None,normal
2026-07-01 00:42:32.644,L-Sign,None,sad
```

### 🎨 Glassmorphic HUD
- Semi-transparent dark header/footer overlay
- Clickable **START/STOP** and **EXIT** buttons with hover states
- Live **FPS counter**
- **Colour-coded** hand skeletons (yellow = Left, magenta = Right)
- **Gold corner brackets** around the tracked face
- **Semi-transparent face mesh dot-cloud** overlay
- Gesture/expression **banners** anchored to each tracked region

---

## 📁 Project Structure

```
├── main.py                  # Main application loop
├── holistic_tracker.py      # Unified face + hand tracking facade
├── hand_detector.py         # MediaPipe HandLandmarker wrapper
├── face_detector.py         # MediaPipe FaceLandmarker wrapper (auto-downloads model)
├── gesture_classifier.py    # Static + dynamic gesture classification
├── expression_recognition.py# Rule-based facial expression classifier
├── visualizer.py            # All OpenCV drawing / HUD rendering
├── logger.py                # CSV state-change logger
├── requirements.txt         # Python dependencies
└── gesture_log.csv          # Auto-generated log file (git-ignored)
```

---

## 🚀 Getting Started

### Prerequisites
- Python **3.9 – 3.13**
- A working webcam
- Windows / macOS / Linux

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/antigravity-motion-tracker.git
cd antigravity-motion-tracker
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

Activate it:
- **Windows:** `.venv\Scripts\activate`
- **macOS/Linux:** `source .venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Windows + Python 3.13 note:** MediaPipe's legacy `solutions` API is not available on Python 3.13. This project uses the modern **MediaPipe Tasks API** exclusively — no workaround needed.

### 4. Run the tracker
```bash
python main.py
```

The app will **automatically download** the required MediaPipe model files (`face_landmarker.task`, `hand_landmarker.task`) on first launch if they are not present.

---

## 🎮 Controls

| Action | How |
|---|---|
| **Start / Pause** tracking | Click the `START SYSTEM` / `PAUSE SYSTEM` button |
| **Quit** | Click `EXIT APP` button, or press `Q` |
| **Close window** | Press the OS window close (×) button |

---

## 🧪 Running Tests

Unit tests cover all 9 static hand gestures and all 6 facial expressions using synthetic landmark coordinates:

```bash
python -m pytest tests/test_gesture_logic.py -v
```

Or run directly:
```bash
python tests/test_gesture_logic.py
```

Expected output:
```
Test Open Palm    -> Classified: Open Palm    ✓
Test Fist         -> Classified: Fist         ✓
...
[SUCCESS] All 9 static hand gesture tests passed!
[SUCCESS] All 6 facial expression tests passed!
```

---

## 🔬 How Expression Recognition Works

The classifier computes five geometric ratios from the 478-point Face Mesh on every frame:

| Metric | Formula | Meaning |
|---|---|---|
| **EAR** | Eye height / Eye width | How open the eyes are |
| **MOR** | Mouth height / Mouth width | How open the mouth is |
| **ER** | Brow-to-eye distance / Eye width | Eyebrow raise level |
| **IBD** | Inner brow gap / Face width | How furrowed the brows are |
| **SR** | (Corner Y − Centre Y) / Mouth width | Smile vs frown direction |

These five values feed a cascading rule tree that outputs one of 6 expression labels. All thresholds are clearly documented in [`expression_recognition.py`](expression_recognition.py).

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.5.5 | Camera capture, drawing |
| `mediapipe` | ≥ 0.9.0 | Hand + Face landmark models |
| `numpy` | ≥ 1.21.0 | Landmark math |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙌 Acknowledgements

- [MediaPipe](https://developers.google.com/mediapipe) by Google for the landmark detection models
- [OpenCV](https://opencv.org/) for real-time video capture and rendering
