# MacBook Computer-Vision Tools

Computer-vision tools built on Google's MediaPipe Tasks API + OpenCV:

1. **🏀 AI Basketball Shooting Coach** — analyze jump shots / free throws for
   per-shot metrics + plain-language coaching, **live from the MacBook camera**
   (`live_coach.py`) or from a recorded clip (`analyze_shots.py`). *(see below)*
2. **Lip Motion Tracker** (`lip_tracker.py`) — tracks your lips and reads out
   mouth metrics (open / smile / pucker / funnel, plus a viseme guess). *(live)*
3. **Magic Hands Fire** (`hand_fire.py`) — conjure a real flame on your palm.
   **Snap your fingers to ignite it**, open your hand to make it roar, close a
   fist to put it out, bring two lit palms together for a bonfire. 🔥 *(live)*
4. **⚔️ Flame Blade** (`sword_fire.py`) — hold a sword (or any stick) and the
   **whole blade catches fire**; the flame trails and sways as you swing, leaves
   a glowing **slash arc (刀光)**, and switches between **5 flame colors**. *(live)*
5. **🌟 Specium Ray** (`specium_ray.py`) — strike Ultraman's **cross pose
   (十字)** and a continuous **blue-white energy beam (死光)** blasts from your
   hand; 4 switchable beam colors. *(live)*

| | | |
|---|---|---|
| ![lips](verify_snapshot.jpg) | ![fire](verify_hand_snapshot.jpg) | ![sword](verify_sword_snapshot.jpg) |
| ![beam](verify_specium_snapshot.jpg) | ![beam colors](verify_specium_colors.jpg) | |

## Setup

Dependencies (already installed in this environment):

```bash
pip install -r requirements.txt
```

The MediaPipe model files are downloaded next to the scripts. If any are
missing, re-download them:

```bash
curl -L -o face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
# basketball coach (pose + ball object detection):
curl -L -o pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
curl -L -o efficientdet_lite2.tflite \
  https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite
```

> **Camera permission (first run):** macOS prompts the first time the camera is
> used — click **Allow**. If no prompt appears, enable it under
> *System Settings → Privacy & Security → Camera* for your terminal
> (Terminal / iTerm / VS Code), then relaunch the terminal.

---

## 🏀 AI Basketball Shooting Coach

Analyze a practice video of jump shots / free throws and get back data **and**
coaching cues — make %, release mechanics, balance, and what to fix next.

```bash
# 1. one-time: click the LEFT then RIGHT rim edge on the first frame, save it
python3 analyze_shots.py practice.mp4 --calibrate --calib rim.json

# 2. analyze the session
python3 analyze_shots.py practice.mp4 --calib rim.json --out-dir out/

# baseline/sideline camera (horizontal misses read as short/long, not left/right)
python3 analyze_shots.py practice.mp4 --calib rim.json --camera-view side

# add a natural-language coaching pass (optional, needs an API key — see below)
python3 analyze_shots.py practice.mp4 --calib rim.json --llm
```

### Filming tips

- One static camera, shooter's **full body + the ball + the rim** all in frame.
- Steady tripod; the rim must not move (it's calibrated once, not tracked).
- A **front/behind** view (facing the rim) reads misses as left/right; a
  **baseline/side** view reads them as short/long — pass `--camera-view side`.
- 30–60 fps. Higher fps gives cleaner release-angle / velocity estimates.

### Real-time mode (live camera)

```bash
python3 live_coach.py                      # default camera; click the rim to calibrate, then shoot
python3 live_coach.py --calib rim.json     # reuse a saved rim calibration
python3 live_coach.py --camera 1 --fast    # other camera + lighter/faster models
python3 live_coach.py --out-dir session/   # also save metrics + plots + coaching on quit
```

On launch you click the **left then right rim edge** once to calibrate, then
shoot. Each attempt is detected live and its result + mechanics (arc, lean,
time-to-release, make/miss) flash on screen; a running make % sits in the HUD.
Press `q` to quit and write the full session (CSV/JSON + plots + coaching).

Controls: `q` quit & save · `c` recalibrate rim · `r` reset session ·
`h` HUD · `s` skeleton · `m` mirror.

Pose + ball inference is ~7 fps on an M1 CPU, so it runs on a **background
thread** while the display stays at full camera frame rate using the latest
detections (smooth video, decoupled analysis). A completed shot is handed to the
*same* analysis the offline path uses, so live metrics match recorded-file
metrics (the verifier asserts this). For a higher inference rate, `--fast` uses
lighter models if present:

```bash
curl -L -o pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
curl -L -o efficientdet_lite0.tflite \
  https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite
```

### How it works

| Stage | What | How |
|---|---|---|
| Ball | per-frame ball detection | MediaPipe `ObjectDetector` (EfficientDet-Lite2, COCO "sports ball") with an HSV-orange + Hough-circle fallback for the small, fast, motion-blurred ball |
| Body | 33-joint pose tracking | MediaPipe `PoseLandmarker` |
| Rim | static rim geometry | one-time calibration (manual click or an auto-detect attempt) — `px_per_ft` comes from the 18-inch rim |
| Shots | segment each attempt | gather → release (fast upward launch onset) → apex → rim-plane crossing |
| Metrics | per shot | a projectile fit + the pose at release |

### Metrics per shot

- **Outcome** — make / miss, and the miss direction (left·right or short·long).
- **Release** — time to release, release height (vs standing height), launch
  angle, ball speed, arc apex, entry angle into the rim.
- **Balance / footwork** — stance width (vs shoulders), lateral lean, base sway.
- **Upper body** — shooting-elbow flare, guide-hand separation, follow-through
  hold time, wrist snap.
- **Consistency** — shot-to-shot spread of release angle, timing, release point.

### Outputs (in `--out-dir`)

- `shots.csv` / `session.json` — per-shot metrics + the session summary
  (make % by zone, distributions, miss-vs-mechanic correlations).
- `annotated.mp4` — ball boxes, pose skeleton, ball trajectory, on-screen metrics.
- `session_locations.png`, `session_distributions.png`, `session_correlations.png`.
- `coaching.json` — 1–3 prioritized issues + matching drills, each tied to the
  data (e.g. *"leaning left ~9° on misses"*, *"flat arc — 39° on misses vs 51° on
  makes"*).

### Coaching layer

A deterministic **rules engine** runs with no network and turns the numbers into
prioritized, drill-backed feedback. The optional `--llm` flag adds a natural-
language pass via the Anthropic API (`pip install anthropic`, set
`ANTHROPIC_API_KEY`; model overridable with `SHOT_COACH_MODEL`, default
`claude-opus-4-8`). If the package or key is missing it silently falls back to
the rules engine.

### Verify without a camera or video

```bash
python3 verify_shot_coach.py
```

The numeric core (tracking, segmentation, release/outcome/body metrics, session
aggregation, the rules-based coaching) is checked end-to-end against a synthetic
shot generator with known ground truth — release angle, make/miss, lean, elbow
flare, stance and timing are all asserted to be recovered. As with the live
demos in this repo, **detection on real footage can only be exercised by running
`analyze_shots.py` on a real clip** (a camera/clip can't be granted headlessly);
the verifier still loads both models and runs the classical ball detector so the
detection plumbing is checked.

The system is built to extend later toward real-time feedback, multiple camera
angles, and player-to-player comparison (the rim is a swappable calibration; the
detectors are pluggable behind `shot_coach/detect.py`).

---

## 🔥 Magic Hands Fire

```bash
python3 hand_fire.py                 # default camera
python3 hand_fire.py --camera 1
python3 hand_fire.py --no-mirror
```

### Gestures

| Do this | And this happens |
|---------|------------------|
| **Snap your fingers** | ignite a flame on that palm (snap again while lit → flare) |
| **Open palm** | the flame grows into a roaring blaze |
| **Closed fist** (hold ~0.25 s) | extinguish it |
| **Two lit palms close together** | merge into a bigger bonfire |

### Controls

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `q` / `Esc` | quit | `c` | clear / extinguish all flames |
| `h` | toggle HUD | `s` | toggle hand skeleton overlay |
| `space` | freeze frame | `m` | toggle selfie mirror |

### How it works

- **Hands** — MediaPipe `HandLandmarker` (VIDEO mode, up to 2 hands) gives 21
  landmarks per hand plus handedness. Each hand keeps its own state, keyed by
  Left/Right, with a grace period so brief tracking dropouts don't snuff the flame.
- **Snap** — a scale-invariant state machine (`SnapDetector`): detects the
  thumb+middle "loaded" pinch, then a fast flick where the middle finger snaps
  *down* toward the thumb base. Normalized by hand size so it works at any
  distance; debounced so one snap = one ignite.
- **Fire** — a GPU-free **heat-field simulation** (`FireSystem`): a low-res
  intensity grid that rises, diffuses, flickers (turbulence) and cools each
  frame, color-mapped through a fire gradient with an additive bloom. Lit hands
  inject heat at their palm into one shared field, so two nearby palms merge
  into a bonfire for free. Frame-rate-independent (rise/cool scaled by `dt`) and
  measured at ~96 FPS @720p — the loop is limited only by hand detection (~30 FPS).

### Verify without a camera

```bash
python3 verify_hand.py
```

Checks the geometry/pose helpers on a real hand image, renders the fire on the
palm (`verify_hand_snapshot.jpg`), unit-tests the snap detector (fires on a
snap, ignores a wave) and the extinguish logic, and benchmarks the fire.

---

## ⚔️ Flame Blade

Hold a real sword — or any long straight object: a stick, ruler, broom — in a
fist and raise it. After a moment the **whole blade catches fire**, and the
flame trails and sways as you swing it.

```bash
python3 sword_fire.py                 # default camera
python3 sword_fire.py --camera 1
python3 sword_fire.py --no-mirror
```

### Gestures

| Do this | And this happens |
|---------|------------------|
| **Grip a sword/stick and hold it up** | the whole blade ignites |
| **Swing it** | the fire trails and sways; fast slashes throw sparks |
| **Open your hand / lower the sword out of frame** | it goes out |
| **Two hands on one hilt** | a fatter two-handed greatsword |
| **Press `f`** | cycle flame color (Ember/Azure/Verdant/Mystic/Spectral) |
| **Press `t`** | toggle the slash-arc (刀光) trail |

![flame colors](verify_sword_colors.jpg)

### Controls

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `q` / `Esc` | quit | `c` | clear / extinguish all |
| `h` | toggle HUD | `s` | toggle hand skeleton |
| `f` | cycle flame color | `t` | toggle slash arc (刀光) |
| `e` | detector debug (blade line) | `space` | freeze frame |
| `m` | toggle selfie mirror | | |

### How it works

- **Grip** — MediaPipe `HandLandmarker` finds the hand wrapping the hilt and
  gives the grip point + a prior blade direction (out of the top of the fist).
- **Blade** — a `SwordDetector` (Canny + Hough lines, anchored at the grip)
  locks onto the actual blade in the image. The key test is *the grip must lie
  on the blade's line*, which rejects background edges (table/door) and the
  forearm; a parallel-double-edge check confirms it's a real blade. It has its
  own confidence + grace so brief motion-blur dropouts don't drop the lock.
  Measured **0.0–0.1° angle error** on synthetic ground truth, and it correctly
  locked onto a real fencer's épée.
- **Fire** — the whole hilt→tip line injects heat into the shared `FireSystem`
  (from Magic Hands Fire), with a tapered body, a white-hot core, and — because
  that heat field persists and rises — a trailing/swaying flame as the blade
  moves, plus a motion-streak "whoosh" and tip sparks on fast slashes.
- **Two-handed** — two close, aligned grips merge into one fatter greatsword;
  far apart or crossed = two independent blades.
- **Color & 刀光** — `f` swaps the heat-field color LUT (and the spark/glint
  tint) live across 5 palettes; the white-hot core stays white for all. `t`
  toggles the slash arc: a bright fading ribbon swept along the blade's recent
  path (brighter the faster you swing), drawn over the fire and gone when still.

It does **not** rely on any sword object-detector model (COCO has no "sword"
class) — the blade is found from image geometry anchored to your hand.

### Verify without a camera

```bash
python3 verify_sword.py
```

Tests blade-detection accuracy on synthetic ground-truth scenes, false-positive
safety (a bare hand and a background line must NOT ignite), the full ignite +
render path on a composited blade (`verify_sword_snapshot.jpg`), the
merge↔separate transitions, the no-phantom-slash re-acquire guard, the flame
colors + slash arc (`verify_sword_colors.jpg`), and a benchmark.

---

## 🌟 Specium Ray (奧特曼十字死光)

Strike Ultraman's cross pose — **one forearm vertical and pointing up, the other
horizontal, crossed into a "+"** — and a continuous blue-white energy beam
blasts out of your raised hand along the forearm. Hold the pose to keep firing;
drop your arms to stop.

```bash
python3 specium_ray.py                 # default camera
python3 specium_ray.py --camera 1
python3 specium_ray.py --no-mirror
```

### What to do

| Do this | And this happens |
|---------|------------------|
| **Cross your forearms into a +** (one up, one across) | the beam charges, then fires continuously |
| **Hold the pose** | the beam keeps blasting (with muzzle flash, sparks, edge impact) |
| **Drop your arms** | the beam fades out |
| **Press `f`** | cycle beam color (Specium / Crimson / Gold / Emerald) |

### Controls

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `q` / `Esc` | quit | `f` | cycle beam color |
| `h` | toggle HUD | `s` | toggle arm skeleton |
| `e` | detector debug (cross point + muzzle) | `space` | freeze frame |
| `m` | toggle mirror | | |

### How it works

- **Body** — MediaPipe `PoseLandmarker` (full model, ~22–28 ms/frame → 30+ FPS
  at 720p) tracks 33 body joints.
- **十字 pose** — `detect_cross` checks the two forearms from the elbows/wrists:
  one within 35° of straight-up (wrist above elbow), the other within 35° of
  horizontal, and the two forearm segments actually crossing — all normalized by
  shoulder width so it works at any distance, gated on landmark visibility, and
  side-agnostic (mirror-safe). Validated **432/432** synthetic crosses fire,
  **0/24** non-cross poses false-fire.
- **Beam** — a `Beam` state machine (idle→charging→firing→fading) ramps a charge
  while the pose is held (with confirm-frames + a grace window + EMA smoothing so
  the beam doesn't jitter or flicker), and `render_beam` composites an *additive*
  energy ray: a white-hot core, a blue-white glow + bloom, a pulsing charge orb,
  a muzzle flash, particles streaming down the beam, and a screen-edge impact.

The beam is bespoke (a dedicated additive renderer), and the demo reuses
`hand_fire.SparkSystem` for the particles. It needs `pose_landmarker_full.task`
(already downloaded for the basketball coach).

### Verify without a camera

```bash
python3 verify_specium.py
```

Tests cross-pose detection (synthetic crosses fire, non-cross poses don't), the
Beam FSM (charge / grace / fade) and edge cases, a true-negative on the real
folded-arms image, the beam render over a photo (`verify_specium_snapshot.jpg`)
and in 4 colors (`verify_specium_colors.jpg`), and a benchmark.

---

## Lip Motion Tracker

```bash
python3 lip_tracker.py               # q quit · m mesh · h hud · space freeze
python3 lip_tracker.py --camera 1
python3 lip_tracker.py --no-mirror
```

Runs MediaPipe `FaceLandmarker` (478-point face mesh + ARKit blendshapes),
draws the lip contours, and reads out:

- **Open (jaw)**, **Smile**, **Pucker** (kiss), **Funnel** (ooh)
- **MAR** — geometric Mouth Aspect Ratio (vertical lip gap ÷ mouth width)
- a coarse **gesture** label and **viseme** (vowel-shape) guess

Offline check (no camera): `python3 verify_image.py sample_face.jpg`

---

## Files

| File | What it does |
|------|--------------|
| `live_coach.py`    | Basketball shooting coach — **real-time from the MacBook camera** (live overlay + HUD, saves the session on quit). |
| `analyze_shots.py` | Basketball shooting coach — analyze a recorded video → CSV/JSON + annotated video + summary + coaching. |
| `verify_shot_coach.py` | Offline check of the whole pipeline (incl. live==batch) on synthetic data (no camera/video). |
| `shot_coach/`      | The coach package: `detect`, `pose`, `analysis`, `live`, `session`, `feedback`, `annotate`, `synth`, `geom`, `types`, `config`. |
| `hand_fire.py`     | Magic Hands Fire live demo (also provides `FireSystem`/`SparkSystem`). |
| `verify_hand.py`   | Offline checks for the fire/snap/geometry (no camera). |
| `sword_fire.py`    | Flame Blade live demo (imports `hand_fire`'s fire system). |
| `verify_sword.py`  | Offline checks for blade detection / ignite / merge (no camera). |
| `specium_ray.py`   | Specium Ray live demo (cross-pose → energy beam). |
| `verify_specium.py`| Offline checks for cross-pose / beam FSM / render (no camera). |
| `lip_tracker.py`   | Lip Motion Tracker live demo. |
| `verify_image.py`  | Offline lip check on a static image. |
| `selftest.py`      | Headless lip check that grabs camera frames. |
| `hand_landmarker.task` / `face_landmarker.task` | MediaPipe hand / face models. |
| `pose_landmarker_full.task` / `efficientdet_lite2.tflite` | MediaPipe pose / object-detector models (shot coach). |

## Notes

- This MediaPipe build (0.10.35, Apple Silicon) ships **only** the Tasks API —
  `mp.solutions.*` is not available; the code uses
  `mediapipe.tasks.python.vision`.
- All numbers above were measured offline; the live camera loop can only be
  exercised by running it yourself (camera access can't be granted headlessly).
