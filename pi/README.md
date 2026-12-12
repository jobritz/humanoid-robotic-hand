# Raspberry Pi Hand Tracking

Run MediaPipe hand tracking on a Raspberry Pi camera and, optionally, send hand data to the browser simulation.

## Requirements

- A 64-bit Raspberry Pi OS installation
- Python 3.11 or 3.12 (the MediaPipe dependency does not support Python 3.13)
- A USB camera or Raspberry Pi camera available to OpenCV
- Internet access for the initial setup

## 1. Install the project

If you have not cloned the repository yet:

```sh
git clone https://github.com/jobritz/humanoid-robotic-hand.git
```

Install the system packages and create a Python virtual environment:

```sh
sudo apt update
sudo apt install -y python3-venv python3-pip
cd humanoid-robotic-hand/pi
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that `python3 --version` reports Python 3.11 or 3.12 before creating the environment. If it reports Python 3.13, install Python 3.12 first, then replace `python3` in the virtual-environment command with `python3.12`.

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

The camera window shows the detected hand and its landmarks. Press **q** or **Esc** to exit. If you have more than one camera, select another camera index:

```sh
python run_hand_tracking.py --camera 1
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

### Gesture threshold

The Pi sends a recognized gesture to the simulation only if the gesture model is at least 80% sure; otherwise it sends the hand without a gesture. To use a different threshold, pass a value from 0 to 1:

```sh
python run_hand_tracking.py --sim 192.168.1.20 --gesture-threshold 0.9
```

The **Gesten-Schwellenwert** (Gesture threshold) slider in the simulation shows the Pi's threshold and changes it while the Pi runs; the Pi then prints, for example, `Gesture threshold set to 90% by the simulation`. When the Pi restarts, the `--gesture-threshold` value applies again. See [Gesture threshold](../browser-simulation/README.md#gesture-threshold) in the simulation guide.

If the runtime is unavailable for your Python version or Raspberry Pi, hand tracking still works; run with `--no-gesture` to send landmarks without gesture predictions.
