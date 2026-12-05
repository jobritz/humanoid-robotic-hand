# Humanoid Robotic Hand

[![License: GPL](https://img.shields.io/badge/License-GPL-blue.svg)](LICENSE)

A research and prototyping project for a humanoid robotic hand. It brings together a browser-based MuJoCo simulation, webcam hand tracking, gesture recognition, a Raspberry Pi integration, and a CAD model.

## Architecture overview

![Architecture diagram](./diagram.svg)

*Generated with gitdiagram.com.*

## What the project does

- **Simulates the hand in a browser:** MuJoCo runs the physics and three.js renders the model. The included Amazing Hand model can be controlled with sliders or webcam-tracked hand movements.
- **Tracks hands locally:** MediaPipe detects hand landmarks in the browser; camera frames are processed locally and are not sent to a server.
- **Recognizes gestures:** A LiteRT model classifies the hand from either its actuator values or its normalized landmarks; both variants can be compared. Training data can be recorded in the browser simulation.
- **Connects a Raspberry Pi:** The Pi can track a hand and send landmarks and gesture predictions to the browser simulation over WebSocket.

## Setup instructions

### Requirements

- Node.js 20 or newer
- A modern browser
- Webcam access for hand tracking (available on `localhost` or over HTTPS)

### Run the browser simulation

```sh
cd browser-simulation
npm install
npm run dev -- --host 0.0.0.0
```

Open the local URL printed by Vite (by default, `http://localhost:5173`). Allow camera access in the browser to try hand tracking.

### Use a Raspberry Pi

The Pi hand-tracking and simulation integration has its own setup instructions in the [Raspberry Pi README](./pi/README.md). To connect a Pi to the simulation, start the Vite server on a trusted local network and use the `--sim` option described there.

### Train a gesture model

See the [gesture model guide](./model/gesture/README.md) for recording data, training, and testing a model used by the browser and Raspberry Pi.

## Project structure

| Path | Purpose |
| --- | --- |
| [`browser-simulation/`](./browser-simulation/) | Browser app, MuJoCo model assets, hand tracking, gesture inference, and Pi WebSocket relay |
| [`pi/`](./pi/) | Raspberry Pi hand tracking and connection to the browser simulation |
| [`model/gesture/`](./model/gesture/) | Gesture-model training and inference tools |
| [`model/`](./model/) | Legacy image-based model training pipeline |
| [`CAD/`](./CAD/) | FreeCAD model for the microcontroller |
| [`esp/`](./esp/) | Obsolete ESP32 firmware projects; retained for reference |
| [`diagram.svg`](./diagram.svg) | Generated architecture diagram |

## ESP32 code status

> **Obsolete:** The ESP32 firmware projects and the associated image-based classifier are legacy code, not the recommended or actively documented path for using this project. They remain in the repository for reference. See the [ESP32 AI README](./esp/esp32ai/README.md) and [ESP32-CAM README](./esp/esp32cam/README.md) only if you need the details.

## License

This project is distributed under the [GPL License](./LICENSE).
