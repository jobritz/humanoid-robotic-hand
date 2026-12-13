# Browser Simulation (MuJoCo + Node.js)

A web app that loads, simulates, and renders MuJoCo models (MJCF/XML, including meshes) in the
browser. Physics runs in the browser using Google DeepMind's official MuJoCo WASM bindings
([`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco)); [three.js](https://threejs.org)
renders the 3D scene.

The webcam can track a hand with the [MediaPipe Hand
Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), map it
to actuator positions, and pass those values to a gesture model. See [Camera and hand
tracking](#camera-and-hand-tracking) and [Gesture model](#gesture-model).
Training data for the gesture model can also be recorded in the app; see [Record training
data](#record-training-data).

Node.js and Vite are used for development and builds.

## Get started

Requires Node.js 20 or newer.

```sh
cd browser-simulation
npm install
npm run dev -- --host 0.0.0.0       # Dev server at http://localhost:5173
```

In Windows PowerShell, `npm` may be blocked because `npm.ps1` is not digitally signed. Use `npm.cmd
install` and `npm.cmd run dev` instead.

## Load models

- **Bundled models:** Each folder in `public/models/` is automatically listed in the model selector.
  Copy the complete model folder, including its XML and `meshes/` or `assets/`, there. Start with a
  specific model using `?model=<folder>` in the URL. The default is `amazing_hand`.
- **Local files:** Choose **Ordner öffnen…** (Open folder…) or drag a folder onto the 3D view.
- **Multiple scenes:** If a folder contains multiple scenes, choose the main XML with **Szene**
  (Scene). `scene.xml` is preferred by default.

Bundled models:

| Folder | Contents |
| --- | --- |
| `amazing_hand/` | The Amazing Hand model (right hand, `MuJoCo.xml` and STL meshes); loaded by default. |

### Amazing Hand (`amazing_hand/MuJoCo.xml`)

- Four fingers (index, middle, ring, and thumb), each with three joints: abduction (`*_abd`, ±35°),
  base joint (`*_mcp`, 0–90°), and middle joint (`*_pip`, 0–90°). The middle joint is coupled to the
  base joint with `<equality>`.
- Eight position actuators: `*_flex` (flexion, 0 to 1.5708 rad) and `*_abd` (abduction, ±0.6109 rad)
  for each finger.

## Controls

| Control | Function |
| --- | --- |
| **Physik (Aktuatoren)** (Physics: actuators) | Runs the simulation in real time; sliders set actuator targets (`data.ctrl`). |
| **Kinematik (Gelenke)** (Kinematics: joints) | Runs without dynamics; sliders set joint angles directly (`data.qpos`). |
| **Kamera aktivieren / beenden** (Enable / stop camera) | Starts or stops the webcam and hand tracking; the preview appears at the lower right. |
| Resolution, color format, JPEG quality | Adjusts the camera image immediately, including while the camera is running. |
| **Simulierte Hand folgt der echten Hand** (Simulated hand follows real hand) | In physics mode, the simulated hand follows the detected hand. |
| Gesture model | Starts the model and displays the gesture recognized from the webcam. |
| **Gesten-Schwellenwerte** (Gesture thresholds) | Minimum confidence for each gesture (default 80%), for the webcam gesture model and the Raspberry Pi. **Speichern** (Save) keeps the values; see [Gesture thresholds](#gesture-thresholds). |
| **Schere, Stein, Papier gewinnen** (Win rock-paper-scissors) | Makes the simulated hand show the winning pose for the detected gesture. |
| **Trainingsdaten aufnehmen** (Record training data) | Select a gesture (keys 1–4), press Space to save one sample, use **Serie** (Batch) to save 50, or download a CSV. |
| Geom groups | Shows or hides geom groups. Groups 0–2 are visible by default; collision geoms are often in group 3. |
| Mouse | Left button rotates, right button pans, and the wheel zooms. |

## Camera and hand tracking

The webcam detects a hand in real time as a first step toward optical teleoperation. Detection runs
entirely in the browser; the camera image does not leave the computer.

1. Choose a resolution and color format. The defaults are VGA 640×480 and color RGB565. Settings can
   be changed while the camera is running.
2. Click **Kamera aktivieren** (Enable camera) and grant camera access in the browser.
3. The lower-right corner of the 3D view shows the mirrored camera image and the 21 detected
   landmarks. The thumb is orange, index finger blue, middle finger green, ring finger yellow, and
   little finger purple. The displayed and processed image is the configured camera image—for
   example grayscale with `GRAYSCALE` or block artifacts with heavy JPEG compression. Small images
   are enlarged using nearest-neighbor scaling.
   The status line shows the detected handedness and confidence, processed frames per second, and
   whether detection uses the GPU or CPU. For example: `Rechte Hand erkannt (98 %) · 30 FPS (GPU)`
   (Right hand detected). The settings also show the latest frame size and webcam resolution, for
   example: `640×480 RGB565: 614,400 bytes per frame · Webcam 640×480`.
4. Below the preview, each finger's flexion and abduction are shown in degrees, calculated from the
   landmarks ([`src/handMapping.js`](src/handMapping.js), using the same calculation as
   `model/gesture/hand_mapping.py` on the Raspberry Pi). Enable **Simulierte Hand folgt der echten
   Hand** (Simulated hand follows real hand) to make the simulated hand follow the movement, with
   light smoothing.
5. Click **Kamera beenden** (Stop camera) to stop the camera and tracking.

**Camera settings** ([`src/camera.js`](src/camera.js)): Resolutions and color formats emulate the
OV2640 camera for the ESP32. This is not needed anymore as the ESP32 is not used.

| Setting | Values |
| --- | --- |
| Resolution | `96X96` through `UXGA` 1600×1200, including `QVGA` 320×240, `VGA` 640×480, and `HD` 1280×720. The webcam image is center-cropped to the selected aspect ratio and scaled. |
| Color format | `RGB565` (color, 16 bit), `YUV422` (color), `GRAYSCALE` (8-bit grayscale), `JPEG` (compressed). |
| JPEG quality | For `JPEG` only: 0–63; lower values mean better quality. |

For hand tracking, use a color image at VGA resolution or higher. At small grayscale resolutions
(for example QVGA `GRAYSCALE`), a flat hand may not be detected.

**Implementation:**
[`@mediapipe/tasks-vision`](https://www.npmjs.com/package/@mediapipe/tasks-vision) runs the Hand
Landmarker in video mode and tracks one hand in the configured camera image. Each new webcam frame
is converted and processed once using `requestVideoFrameCallback`. Processing prefers the GPU
through WebGL and automatically falls back to the CPU if that fails. On a laptop with Intel Iris Xe,
measured performance was about 18 ms per frame on the GPU and 60 ms on the CPU; CPU processing also
noticeably reduces the simulation frame rate. The WASM runtime comes from the npm package. The model
is stored at `public/mediapipe/hand_landmarker.task` so the app also works offline. It is the
official [`float16/1`
model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task),
Apache-2.0 licensed, about 7.8 MB.

**Result for each camera frame** (`window.sim.hand`; `null` if the camera is off or no hand is
detected):

| Field | Contents |
| --- | --- |
| `landmarks` | 21 `{x, y, z}` points. `x` and `y` are normalized to the unmirrored camera image (0–1); `z` is depth relative to the wrist (smaller means closer to the camera, approximately scaled like `x`). |
| `worldLandmarks` | 21 `{x, y, z}` points in meters, with an origin approximately at the center of the hand. Used to calculate actuator positions. |
| `handedness` | `'Left'` or `'Right'`: the person's actual hand. |
| `score` | Confidence of the handedness classification (0–1). |

Landmark indices: 0 wrist · 1–4 thumb (CMC, MCP, IP, tip) · 5–8 index finger (MCP, PIP, DIP, tip) ·
9–12 middle finger · 13–16 ring finger · 17–20 little finger.

**Notes and troubleshooting**

- Camera access requires a secure context: `http://localhost` (the development server) or HTTPS. If
  you open the page from another device using its IP address (with `npm run dev -- --host`), the
  browser blocks camera access.
- If camera access is denied, allow it in the browser's site settings (the icon to the left of the
  address bar).
- If the camera is busy, close other apps using it (Teams, Zoom, or the camera app).
- If no camera is found, check that it is connected and enabled. Some laptops have a camera cover or
  a hardware key.
- The first GPU startup may take a few seconds and briefly pause the UI while shaders compile. The
  browser caches the shaders; later startups take less than a second.
- **Handedness:** Older MediaPipe documentation assumes mirrored selfie images. In the version used
  here, MediaPipe reports the actual hand directly from the unmirrored camera image, verified with
  the official `right_hands.jpg` and `left_hands.jpg` test images. Only the displayed image is
  mirrored with CSS.

## Connect a Raspberry Pi

The Raspberry Pi detects the hand and gesture and sends them to the simulation, where the model
follows the real hand. The simulation runs in a browser (`localhost`) and cannot accept connections
itself, so the **development server** exposes two WebSocket endpoints and relays data from the Pi to
the page ([`piRelay.js`](piRelay.js), enabled in `vite.config.js`; also works with `npm run
preview`):

```text
Raspberry Pi ──ws://<computer>:5173/pi──▶ Dev server (relay) ──ws://localhost:5173/sim──▶ Browser (simulation)
```

**Start**

1. Start the simulation with `npm run dev` (same computer only), or `npm run dev -- --host` if the
   Pi is on another device. This exposes the server on the local network. It has no login, so use it
   only on a trusted network. Open the page in the browser at `http://localhost:5173`.
2. On the Pi, run `python run_hand_tracking.py --sim <computer-ip>` (see the [Pi
   README](../pi/README.md)).
3. The **Raspberry Pi** panel shows the connection (for example, `Hand vom Raspberry Pi (Rechte
   Hand, 98 %)` — hand received from the Pi) and the detected gesture. **Simulierte Hand folgt dem
   Raspberry Pi** (Simulated hand follows Raspberry Pi) toggles control. When the Pi is sending
   data, it takes priority over the webcam. If it stops sending for 0.5 seconds, control returns to
   the webcam. In win mode, the hand responds to the gesture received from the Pi. The
   **Gesten-Schwellenwerte** (Gesture thresholds) sliders show the Pi's thresholds and change them; see
   [Gesture thresholds](#gesture-thresholds).

**Message format** (WebSocket text, JSON, one message per camera frame; Pi → simulation; abbreviated example):

```json
{"type":"hand",
 "hand":{"relativeLandmarks":[[0,0,0],[0.0123,-0.0211,0.0004], "... 21 points ..."],"handedness":"Right","score":0.98},
 "gesture":{"label":"rock","score":0.97},
 "gestureThresholds":{"values":{"rock":0.7,"paper":0.8,"scissors":0.8},
                      "saved":{"rock":0.8,"paper":0.8,"scissors":0.8}}}
```

- `relativeLandmarks` contains the 21 MediaPipe world landmarks in meters, **relative to the wrist**
  (landmark 0 is subtracted, so it is `[0,0,0]`), in MediaPipe order.
  [`src/handMapping.js`](src/handMapping.js) maps them to the eight actuator positions, just as it
  does for the webcam. The calculation uses only differences, so the values are the same with or
  without subtracting the wrist.
- `hand` is `null` when the Pi does not detect a hand. `gesture` is `null` when there is no gesture
  model or no hand. Labels are from the model's `labels.txt` (`rock`, `paper`, `scissors`,
  `nothing`).
- The page rejects an entire invalid message (wrong point count, `null`/`NaN` coordinates, or
  invalid JSON) so the hand is never left partially updated.
- The relay sends `{"type":"status","pi":1,"sim":1}` whenever the number of connected Pis or
  simulations changes.
- `gestureThresholds` contains the Pi's [gesture thresholds](#gesture-thresholds): the current `values`
  and the `saved` ones, which apply after a restart. The Pi does not send gestures below their threshold.
  The field is missing when the Pi runs no gesture model. In the other direction, the page sends only
  `{"type":"gestureThresholds","values":{"rock":0.7,"paper":0.8,"scissors":0.8},"save":false}`; with
  `"save":true`, the Pi also saves the values. The relay forwards this message if every value is a number
  from 0 to 1 and drops every other message from a simulation.

**Performance:** The relay forwards text without parsing it (TCP_NODELAY, no compression). If a
simulation's send buffer exceeds 64 kB, an old frame is dropped instead of building a queue. The Pi
uses a dedicated thread that sends only the newest frame. Actuator targets are set immediately when
a message arrives; the panel sliders catch up once per frame. Smoothing is the same as for the
webcam (`Smoother(0.5)` in `main.js`). A ping every 10 seconds detects dropped connections (for
example, power or Wi-Fi loss); the Pi and simulation reconnect automatically.

**From the console:** `window.sim.pi` exposes `connected`, `hand`, `actuators`, `gesture`, and
`active`.

## Gesture model

The model recognizes the gesture (rock, scissors, paper, or no gesture) made by the **real hand in
front of the camera**. It is trained with [`model/gesture`](../model/gesture/README.md) and comes in
two input variants, which are compared in SCRUM-43:

| Variant | Model input | Calculated by |
| --- | --- | --- |
| Actuators | 8 actuator positions in radians | `landmarksToActuators()` in [`src/handMapping.js`](src/handMapping.js) |
| Landmarks | 21 landmarks normalized to the hand (63 values) | `landmarksToFeatures()` in [`src/handMapping.js`](src/handMapping.js) |

The page detects the variant from the model's input size (8 or 63) and prepares the input
accordingly. Both are calculated directly from the MediaPipe world landmarks, without going through
the simulated hand. This is the same path used on the Raspberry Pi.

1. Every model in a subfolder of `model/gesture/output/` (for example, `actuators/` and
   `landmarks/`) appears in the selector automatically; the actuator model is selected by default.
   To use another model, choose **Datei öffnen…** (Open file…) and select both `gesture.tflite` and
   `labels.txt`.
2. Enable the camera and click **Modell starten** (Start model).
3. Show a gesture to the camera. The UI shows a result such as `Erkannt: Schere (97 %)`
   (Recognized: scissors), followed by the probability of each gesture.
4. **Schere, Stein, Papier gewinnen** (Win rock-paper-scissors): the simulated hand shows the
   gesture that beats the recognized gesture—paper beats rock, scissors beat paper, and rock beats
   scissors. It remains still for “no gesture.” This works in physics mode. While win mode is
   active, the simulated hand does not follow the real hand.

### Live model comparison

**Modellvergleich (live)** runs all bundled models on the same camera frames at the same time, so
you can compare the actuator and landmark variants in front of the camera:

1. Enable the camera and click **Vergleich starten** (Start comparison).
2. Choose the gesture you are about to show under **Gezeigte Geste** (this resets the statistics),
   then show it for a while. Also try difficult cases: a turned or tilted hand, a hand farther away,
   or the left hand.
3. Each model shows its current result and, since the last reset, **Treffer** (share of frames with
   the chosen gesture), average confidence, **Wechsel** (how often the result changed; fewer is more
   stable), the number of frames, and the time per evaluation. With **Keine Geste** (no gesture)
   selected, a high hit rate means few false alarms: show in-between poses, half gestures, or a
   relaxed hand.

The offline comparison with recorded data is `model/gesture/compare_inputs.py` (see the
[gesture model guide](../model/gesture/README.md#compare-the-input-variants)).

The model input is `float32 [1, 8]` in radians, in the order `index_flex, index_abd, middle_flex,
middle_abd, ring_flex, ring_abd, thumb_flex, thumb_abd`, or `float32 [1, 63]` for the landmark
variant. Models with a different input (for example, image models) are rejected with an error.

**Implementation:** [LiteRT.js](https://www.npmjs.com/package/@litertjs/core) (`@litertjs/core`, the
successor to TensorFlow Lite for the web) runs on the CPU using WebAssembly and XNNPACK. Vite serves
the WASM runtime at `/litert/` and copies it to `dist/litert/` during a build (see
`vite.config.js`). Keras stores the batch size as dynamic, which LiteRT.js does not accept;
[`src/tfliteInfo.js`](src/tfliteInfo.js) sets it to a fixed size in a copy before loading. LiteRT.js
`INFO` and `WARNING` messages in the browser console during loading are normal.

## Gesture thresholds

A recognized gesture counts only if the model is at least this sure (score ≥ threshold, 0–1, default
0.8). Below the threshold, the Raspberry Pi does not send the gesture to the simulation (later, to the
Amazing Hand), and the page does not react to it. Stein (rock), Schere (scissors) and Papier (paper) each
have their own threshold; `nothing` has none because it triggers no action. The thresholds apply to the
webcam gesture model and the Pi.

Moving a slider under **Gesten-Schwellenwerte** (Gesture thresholds) applies the value immediately, so you
can try it out. **Speichern** (Save) keeps the values:

| | Reload the page without a Pi | Restart the Pi |
| --- | --- | --- |
| Changed, not saved | Last saved values | Last saved values |
| Saved | Your values | Your values |

- **Where they are saved:** in the browser (`localStorage`) and on the Pi (`pi/gesture_thresholds.json`).
  If no Pi is connected when you save, it receives the values the next time it connects.
- **Webcam:** Below the threshold, the page shows the result as uncertain, for example `Unsicher: Stein
  (79 %) – erst ab 80 %` (uncertain: rock, only from 80%), and win mode waits. A line on each probability
  bar marks the threshold of that gesture.
- **Raspberry Pi:** The sliders show the Pi's values and send changes to the Pi, which applies them from
  its next frame. If the Pi was started with `--gesture-threshold`, those values apply first (see the [Pi
  README](../pi/README.md#gesture-thresholds)). If the Pi sees a hand but the gesture does not reach its
  threshold, the **Raspberry Pi** panel shows `Keine Geste erreicht ihren Schwellenwert` (no gesture
  reaches its threshold).
- The text below the button says whether the values are saved and which devices they apply to.

Raise a threshold if the hand reacts to uncertain poses; lower it if clear gestures are missed.

## Record training data

This records data for the [gesture model](../model/gesture/README.md). Each sample contains the
selected gesture, the MediaPipe landmarks with the handedness, and the eight actuator positions
calculated from them. That is enough to train both input variants (actuators and landmarks) from the
same recording.

1. Enable the camera (see [Camera and hand tracking](#camera-and-hand-tracking)).
2. Select a gesture: rock, scissors, paper, or no gesture. Keys 1–4 work as well, as in
   `model/capture_images.py`.
3. Show the gesture with your real hand and record it:
   - Press **Space** or click **Als … speichern** (Save as …) to save one sample from the current
     camera frame.
   - Click **Serie** (Batch) to record 50 samples after a three-second countdown, at five samples
     per second. Only frames with a detected hand are counted. Move, rotate, and change the distance
     of your hand during the batch. The gesture cannot be changed while a batch is running.

   The camera preview briefly flashes for each saved sample. If **Simulierte Hand folgt der echten
   Hand** (Simulated hand follows real hand) is enabled, the simulated hand shows the position being
   recorded.
4. Repeat for the other gestures. The UI shows the number of samples for each gesture.
5. Click **CSV herunterladen** (Download CSV) to save all samples as `gesten_<date>_<time>.csv`. The
   browser warns before closing or reloading if there is unsaved data. **Letztes löschen** (Delete
   last) removes the latest sample; **Alles verwerfen** (Discard all) removes all samples after
   confirmation.
6. Put the CSV file in `model/gesture/data/` and commit it so the whole team can train with all
   recordings.
7. Train with all recordings as described in the [gesture model guide](../model/gesture/README.md).
   To try the result in the browser, choose **Datei öffnen…** in the gesture model section.

**Tips for useful data**

- Collect a few hundred samples per gesture from multiple batches: use different people, left and
  right hands, distances, angles, locations, and lighting conditions.
- For “no gesture,” include many **different** hand shapes that are not one of the three gestures
  (for example, a raised index finger or a partly open hand). The model only knows the examples it
  has seen. In one test, it classified thumbs-up as paper because the “no gesture” data only
  contained a raised index finger.
- For the **actuator** variant, avoid “no gesture” shapes in which the index, middle, and ring fingers
  are all bent, such as thumbs-up or a raised little finger. The hand has no little finger, and a
  different thumb position alone is not enough to tell these shapes apart from rock. Recorded as “no
  gesture,” they made the model mistake real fists for “no gesture.” The **landmark** variant still
  sees the little finger and the thumb in detail, so such shapes are useful “no gesture” examples for
  it.
- Samples from one batch are very similar. The training script therefore tests with whole batches
  that were not used for training. For an even more honest check, use a separate recording made
  later: `python predict_gesture.py --csv new_recording.csv`.
- Fill in **Person** (optional) with a name or initials. The comparison script can then train on all
  but one person and test on the remaining one, which shows how well a model recognizes a hand it has
  never seen. With two people this is the most important test.

**CSV columns** (same columns as `Testdaten Roboterhand.csv`):

| Columns | Contents |
| --- | --- |
| `timestamp` | Recording time (ISO 8601, UTC). |
| `label` | Gesture from the model's `labels.txt`: `rock`, `scissors`, `paper`, or `nothing`. |
| `handedness`, `score` | `Left` or `Right` and the confidence of that classification. |
| `x0` … `z20` | 21 image landmarks (`x` and `y` range from 0 to 1 in the unmirrored image). |
| `wx0` … `wz20` | 21 world landmarks in meters, used to calculate actuator positions. |
| `index_flex` … `thumb_abd` | Eight actuator positions in radians, calculated by `handMapping.js`. |
| `person` | Who recorded the sample (field **Person**, optional, may be empty). |

The training script calculates the model input from `wx0` … `wz20` and `handedness` (actuator
positions or normalized landmarks, depending on the variant), so the values always match the current
mapping. Files without world landmarks can still be used for the actuator variant, which then reads
the eight actuator columns. The actuator columns in
`Testdaten Roboterhand.csv` instead contain target poses used to calibrate the mapping, and almost
all rows have no labels. That file is therefore not suitable for training the gesture model.

Tested in the browser with the official MediaPipe test images: one batch each for rock (fist),
scissors (victory sign), paper (flat hand), and no gesture (raised index finger) was recorded and
downloaded, then used to run `train_gesture_model.py` (all checks passed). The resulting model
recognized all four gestures in the simulation.

## Control interface

The browser exposes `window.sim`:

```js
window.sim.setControls({ index_flex: 0.8, thumb_abd: 0.3 }); // Actuator targets in rad (physics mode)
window.sim.setJoints({ index_mcp: 0.8, index_pip: 0.8 });    // Joint angles in rad (kinematics mode)
window.sim.hand                                            // Latest camera hand result (see above) or null
window.sim.handActuators                                   // Its eight actuator positions in rad, or null
window.sim.camera.setConfig({ frameSize: 'HD', pixelFormat: 'JPEG' }); // Configure camera, including while running
window.sim.camera.config                                   // { frameSize, pixelFormat, jpegQuality }
window.sim.camera.frame                                    // Latest camera frame { buf, len, width, height, format, timestamp } or null
window.sim.gestureThresholds                               // Gesture thresholds 0–1: { rock, paper, scissors }
window.sim.setGestureThresholds({ rock: 0.7 })             // Change them like the sliders, also on the Pi
window.sim.saveGestureThresholds()                         // Keep them like "Speichern"
window.sim.pi.gestureThresholds                            // Reported by the Pi: { values, saved }, or null if it runs no gesture model
window.sim.model / window.sim.data / window.sim.mujoco    // Direct access to MuJoCo

// Gesture model (actuators)
window.sim.gestureModel.inputs             // The order of the eight actuator inputs
window.sim.gestureModel.info               // Loaded model { name, size, inputType, labels, operators } or null
window.sim.gestureModel.result             // Latest result { inputs, values, label, score, inferenceMs } or null
await window.sim.gestureModel.load(url, labelsText) // Load model (URL, File, Uint8Array) + labels.txt text or array
await window.sim.gestureModel.run([1.57, 0, 1.57, 0, 1.57, 0, 1.57, 0]) // Classify values -> { values, label, score }
await window.sim.gestureModel.run()        // Classify the latest hand detected by the camera
window.sim.compare                         // Live comparison: [{ title, inputType, stats }] per bundled model

// Training data (see "Record training data")
window.sim.recording.count                 // Number of recorded samples
window.sim.recording.counts                // Count by gesture, e.g. { rock: 50, paper: 12 }
window.sim.recording.toCsv()               // CSV contents, as saved by "Download CSV"

// Example: distance between the thumb and index fingertips in centimeters
const p = window.sim.hand.worldLandmarks;
Math.hypot(p[4].x - p[8].x, p[4].y - p[8].y, p[4].z - p[8].z) * 100;
```

## Project files

```text
browser-simulation/
├─ index.html          UI
├─ vite.config.js      Dev server/build, manifest of files under public/models, LiteRT runtime
├─ public/
│  ├─ models/          Bundled MuJoCo models (one folder per model)
│  └─ mediapipe/       Hand Landmarker model (hand_landmarker.task)
├─ test/               npm test: handMapping.js parity with hand_mapping.py and training-data checks
└─ src/
   ├─ main.js          UI, simulation loop, camera, gesture model, recording, window.sim
   ├─ mujoco.js        WASM engine loading and compilation through the virtual filesystem
   ├─ renderer.js      three.js rendering of geoms (primitives and meshes)
   ├─ camera.js        Webcam with configurable resolution, color format, and JPEG quality
   ├─ handTracking.js  MediaPipe Hand Landmarker and preview landmark overlay
   ├─ handMapping.js   MediaPipe landmarks → actuator positions or normalized landmarks (same as model/gesture/hand_mapping.py)
   ├─ gestureModel.js  Gesture model, input actuators or normalized landmarks (LiteRT.js)
   ├─ recording.js     Collects and exports gesture-model training data as CSV
   ├─ tfliteInfo.js    Reads inputs, outputs, quantization, and operators from .tflite files
   ├─ gestureThreshold.js  Gesture thresholds: defaults and the message to the Pi (also used by piRelay.js)
   ├─ gestureThresholdSettings.js  Changes and saves the gesture thresholds and syncs them with the Pi
   └─ style.css
```

The gesture model is stored outside this directory, in `../model/gesture/output/`. `vite.config.js`
allows the development server to access the `model/` directory.
