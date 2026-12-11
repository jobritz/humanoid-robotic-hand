"""Start the live camera preview with MediaPipe hand tracking and optionally control the browser simulation."""

import argparse
import os
import subprocess
import sys

# The bundled OpenCV Qt plugin may not include Wayland support. Use XWayland
# when available, while allowing an explicit QT_QPA_PLATFORM override.
if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from gesture_threshold import GestureThresholds, threshold_argument
from hand_tracker import HandTracker, draw_combined_surface


def open_simulation_link(address):
    from simulation_link import SimulationLink

    try:
        return SimulationLink(address, on_event=lambda text: print(text, file=sys.stderr))
    except ValueError as error:
        raise SystemExit(f"Invalid --sim address: {error}")


def load_classifier(model_path):
    """Gesture model of model/gesture; without it the hand is still sent (and a hint is printed)."""
    try:
        from gesture_classifier import GestureClassifier

        return GestureClassifier(model_path)
    except Exception as error:  # noqa: BLE001 - missing package or model file must not stop the hand tracking
        print(f"Gesture model not available, sending only the hand: {error}", file=sys.stderr)
        return None


class RpicamCamera:
    """Read MJPEG frames from rpicam-vid without Python libcamera bindings."""

    _MAX_FRAME_SIZE = 16 * 1024 * 1024

    def __init__(self):
        try:
            self._process = subprocess.Popen(
                [
                    "rpicam-vid",
                    "--timeout",
                    "0",
                    "--nopreview",
                    "--codec",
                    "mjpeg",
                    "--output",
                    "-",
                ],
                stdout=subprocess.PIPE,
                bufsize=0,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                "rpicam-vid was not found. Install the Raspberry Pi camera tools "
                "with 'sudo apt install rpicam-apps'."
            ) from error

        self._buffer = bytearray()

    def read(self):
        while True:
            start = self._buffer.find(b"\xff\xd8")
            if start >= 0:
                if start:
                    del self._buffer[:start]
                end = self._buffer.find(b"\xff\xd9", 2)
                if end >= 0:
                    encoded_frame = bytes(self._buffer[: end + 2])
                    del self._buffer[: end + 2]
                    frame = cv2.imdecode(
                        np.frombuffer(encoded_frame, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if frame is not None:
                        return True, frame
                    continue
                if len(self._buffer) > self._MAX_FRAME_SIZE:
                    raise RuntimeError("Received an oversized frame from rpicam-vid.")
            elif len(self._buffer) > 1:
                del self._buffer[:-1]

            chunk = self._process.stdout.read(4096)
            if not chunk:
                return_code = self._process.poll()
                if return_code is not None:
                    raise RuntimeError(
                        f"rpicam-vid stopped with exit code {return_code}; "
                        "check the camera output above."
                    )
                return False, None
            self._buffer.extend(chunk)

    def release(self):
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process.stdout.close()


def open_camera(camera_index):
    if camera_index is None:
        return RpicamCamera()

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {camera_index}. Check the camera connection and permissions."
        )
    return camera


def main():
    parser = argparse.ArgumentParser(description="Live MediaPipe hand tracking")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="OpenCV camera index for a USB camera (default: Raspberry Pi camera via rpicam-vid)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run tracking without opening a preview window",
    )
    parser.add_argument(
        "--sim",
        metavar="HOST",
        help="Send hand and gesture to the browser simulation, e.g. 192.168.1.20, 192.168.1.20:5173 or "
        "localhost (the simulation must be running: npm run dev -- --host)",
    )
    parser.add_argument(
        "--no-gesture",
        action="store_true",
        help="Do not run the gesture model (only send the hand landmarks to the simulation)",
    )
    parser.add_argument(
        "--gesture-threshold",
        type=threshold_argument,
        metavar="0..1",
        help="Send a recognised gesture only if its confidence reaches this value: 0.9 for all gestures or "
        "rock=0.9,paper=0.7 for single ones (default: the values saved in the browser simulation, otherwise 0.8)",
    )
    parser.add_argument(
        "--gesture-model",
        metavar="FILE",
        help="TFLite gesture model (default: model/gesture/output/actuators/gesture.tflite, labels.txt next to it; "
        "for the landmark model: model/gesture/output/landmarks/gesture.tflite)",
    )
    args = parser.parse_args()
    link = open_simulation_link(args.sim) if args.sim else None
    classifier = None if args.no_gesture or not args.sim else load_classifier(args.gesture_model)
    gesture_thresholds = GestureThresholds(args.gesture_threshold)
    if classifier is not None:
        link.gesture_thresholds = gesture_thresholds  # reported to the simulation, which may change and save them
    last_gesture = None
    coordinate_mode = {"value": "relative"}

    camera = open_camera(args.camera)

    try:
        with HandTracker() as tracker:
            window_name = "MediaPipe Hand Tracking"
            if not args.no_display:
                cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

                def toggle_coordinates(event, x, y, _flags, _userdata):
                    if event == cv2.EVENT_LBUTTONDOWN and 868 <= x <= 1068 and 8 <= y <= 38:
                        coordinate_mode["value"] = (
                            "world"
                            if coordinate_mode["value"] == "relative"
                            else "relative"
                        )

                cv2.setMouseCallback(window_name, toggle_coordinates)

            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Could not read a frame from the camera.")

                hand_data = tracker.detect(frame)
                if link is not None:
                    gesture = classifier.classify(hand_data) if classifier is not None else None
                    gesture = gesture_thresholds.apply(gesture)  # not sure enough: not sent
                    link.send(hand_data, gesture)
                    if gesture is not None and gesture[0] != last_gesture:
                        last_gesture = gesture[0]
                        print(f"Gesture: {gesture[0]} ({gesture[1]:.0%})", file=sys.stderr)
                if not args.no_display:
                    surface = draw_combined_surface(
                        frame,
                        hand_data,
                        coordinate_mode["value"],
                    )
                    cv2.imshow(window_name, surface)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    if key == ord("w"):
                        coordinate_mode["value"] = (
                            "world"
                            if coordinate_mode["value"] == "relative"
                            else "relative"
                        )
    finally:
        if link is not None:
            link.close()
        camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
