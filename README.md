# Lip Motion Tracker (MacBook camera)

A real-time demo that uses the MacBook's built-in camera to track lip motion.
It runs MediaPipe's **FaceLandmarker** (478-point face mesh + ARKit-style
blendshapes), draws the lips live, and reads out mouth metrics:

- **Open (jaw)** — how open the mouth is (`jawOpen`)
- **Smile** — average of `mouthSmileLeft` / `mouthSmileRight`
- **Pucker** — lips pushed forward, "kiss" shape (`mouthPucker`)
- **Funnel** — "ooh" shape (`mouthFunnel`)
- **MAR** — geometric Mouth Aspect Ratio (vertical lip gap ÷ mouth width)
- a coarse **gesture** label and **viseme** (vowel-shape) guess

![example](verify_snapshot.jpg)

## Files

| File | What it does |
|------|--------------|
| `lip_tracker.py`   | The live demo (opens a window with the camera feed). |
| `selftest.py`      | Headless check: grabs camera frames, prints metrics, saves a snapshot. |
| `verify_image.py`  | Offline check on a static image — no camera needed. |
| `face_landmarker.task` | The MediaPipe model (downloaded, ~3.7 MB). |

## Setup

Dependencies (already installed in this environment):

```bash
pip install -r requirements.txt
```

If the model file is missing, download it:

```bash
curl -L -o face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## Run the live demo

```bash
python3 lip_tracker.py
```

**First run will ask for camera permission.** macOS shows a prompt the first
time the camera is used; click **Allow**. If you don't see a prompt (or denied
it earlier), enable it manually:

> System Settings → Privacy & Security → Camera → enable your terminal
> (Terminal / iTerm / VS Code — whichever you launched it from), then
> relaunch the terminal.

Keys while the window is focused:

| Key | Action |
|-----|--------|
| `q` / `Esc` | quit |
| `m` | toggle the lip-mesh dots |
| `h` | toggle the HUD panel |
| `space` | freeze / unfreeze the frame |

Options:

```bash
python3 lip_tracker.py --camera 1     # use a different camera index
python3 lip_tracker.py --no-mirror    # disable the selfie mirror
```

## Verify without a camera

```bash
python3 verify_image.py sample_face.jpg
```

This runs the entire detection + drawing + metrics pipeline on a still image and
writes `verify_snapshot.jpg`.

## How it works

1. OpenCV captures frames from the camera (AVFoundation backend on macOS).
2. Each frame goes to MediaPipe FaceLandmarker in `VIDEO` mode, returning
   478 normalized 3-D landmarks plus 52 blendshape scores.
3. The lip landmark loops (`OUTER_LIP` / `INNER_LIP` in `lip_tracker.py`) are
   drawn as contours; the mouth opening is filled with a color that shifts from
   cyan → red as it opens.
4. Blendshapes drive the metric bars and the gesture/viseme classifier; the
   geometric MAR is computed from inner-lip vertical gaps over mouth width.
