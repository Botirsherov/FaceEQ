# FaceEQ 

**BUILDCORED ORCAS — Day 5**

> Your head becomes a rotary encoder. Yaw scrubs the track. Pitch rides the speed.

---

## What it does

FaceEQ hijacks your webcam and turns your skull into a DJ controller.

| Head movement | Effect |
|---|---|
| Turn **left** | Rewind the track |
| Turn **right** | Fast-forward |
| Tilt **up** | Speed up (up to 2×) |
| Tilt **down** | Slow down (down to 0.5×) |
| Stay **centred** | Neutral — 1× speed, no scrub |

A HUD overlays live yaw/pitch bars, a timeline scrubber, and a crosshair that floats with your head position so you can see exactly what the system is reading.

---

## Hardware concept

A **rotary encoder** outputs pulses proportional to angular displacement. A microcontroller reads those pulses and maps them to position or value changes — e.g., a dial controlling an audio seek position.

FaceEQ mirrors that exactly in software:

- **Yaw axis** → encoder rotating on one axis → audio seek position (seconds)
- **Pitch axis** → encoder rotating on a second axis → playback speed (multiplier)

Head rotation = angular displacement → MediaPipe FaceMesh reads 478 landmarks → a PnP solve (6-point geometry) yields real rotation angles in degrees → those degrees are mapped to encoder-style deltas and applied to the audio state every frame.

When you eventually wire this to hardware, yaw and pitch values map directly to two rotary encoder outputs going into a microcontroller's interrupt pins.

---



## Run it

### Prerequisites

- Python **3.11** (not 3.12/3.13 — MediaPipe is incompatible)
- Webcam
- An MP3 or WAV file named **`track.mp3`** placed in the same folder as `main.py`




### Controls

| Key | Action |
|---|---|
| `SPACE` | Pause / resume |
| `Q` / `ESC` | Quit |

---
