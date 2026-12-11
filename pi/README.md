# Raspberry Pi Hand Tracking

Run MediaPipe hand tracking on a Raspberry Pi camera and, optionally, send hand data to the browser simulation.

## Requirements

- A 64-bit Raspberry Pi OS installation
- Python 3.11 or 3.12 (the MediaPipe dependency does not support Python 3.13)
- A Raspberry Pi camera supported by `rpicam` or a USB camera
- Internet access for the initial setup

## 1. Install the project

If you have not cloned the repository yet:

```sh
git clone https://github.com/jobritz/humanoid-robotic-hand.git
```

Install the system packages and create a Python virtual environment:

```sh
sudo apt update
sudo apt install -y python3-venv python3-pip python3-picamera2
cd humanoid-robotic-hand/pi
python3 --version
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`python3-picamera2` provides access to the Raspberry Pi camera through `libcamera`. Use the Picamera2 package installed by `apt`, not a `pip install picamera2`: `libcamera` is a native system binding and must be available to the same Python version. Create the virtual environment from the system Python with `--system-site-packages` so it can access those bindings. Check that `python3 --version` reports Python 3.11 or 3.12 before creating the environment. If it reports Python 3.13, install Python 3.12 first only if the apt-installed Picamera2/libcamera bindings are also available for that Python version.

The virtual environment is active when your shell prompt shows `(.venv)`. Activate it again whenever you open a new terminal:

```sh
cd humanoid-robotic-hand/pi
source .venv/bin/activate
```

## 2. Test the camera

With the virtual environment active, start hand tracking:

```sh
python run_hand_tracking.py
```

The Raspberry Pi camera is used by default. The camera window shows the detected hand and its landmarks. Press **q** or **Esc** to exit. To use a USB camera instead, pass its OpenCV camera index:

```sh
python run_hand_tracking.py --camera 0
```

To run without a display window:

```sh
python run_hand_tracking.py --no-display
```

## 3. Connect to the browser simulation

On the computer that will run the browser, start the simulation so it is available on your local network:

```sh
cd humanoid-robotic-hand/browser-simulation
npm install
npm run dev -- --host 0.0.0.0
```

Keep the server on a trusted network; it does not require a login. Find the computer's local IP address and open `http://localhost:5173` in its browser.

On the Raspberry Pi, send tracking data to that computer. Replace the example address with the computer's IP:

```sh
cd humanoid-robotic-hand/pi
source .venv/bin/activate
python run_hand_tracking.py --sim 192.168.1.20
```

The default simulation port is `5173`. To run without a camera window, add `--no-display`.

### Gesture thresholds

The Pi sends a recognized gesture to the simulation only if the gesture model is sure enough; otherwise it sends the hand without a gesture. Rock, paper and scissors each have their own threshold, 80% by default.

Set the thresholds in the simulation under **Gesten-Schwellenwerte** (Gesture thresholds) while the Pi runs. Moving a slider applies until the Pi restarts. **Speichern** (Save) also writes the values to `gesture_thresholds.json` in this folder, so they apply after every restart; delete the file to return to 80%. The Pi prints each change, for example `Gesture thresholds saved by the simulation: rock 70%, paper 80%, scissors 90%`.

To start with other values than the saved ones, pass one value from 0 to 1 for all gestures, or values for single gestures:

```sh
python run_hand_tracking.py --sim 192.168.1.20 --gesture-threshold 0.9
python run_hand_tracking.py --sim 192.168.1.20 --gesture-threshold rock=0.9,paper=0.7
```

See [Gesture thresholds](../browser-simulation/README.md#gesture-thresholds) in the simulation guide.

If the runtime is unavailable for your Python version or Raspberry Pi, hand tracking still works; run with `--no-gesture` to send landmarks without gesture predictions.

The gesture model defaults to the actuator variant (`model/gesture/output/actuators/gesture.tflite`). To use the landmark variant, pass it explicitly; the Pi detects the variant from the model's input size and also passes the handedness that this variant needs:

```sh
python run_hand_tracking.py --sim 192.168.1.20 --gesture-model ../model/gesture/output/landmarks/gesture.tflite
```
