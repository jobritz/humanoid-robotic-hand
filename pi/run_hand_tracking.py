"""Start the live camera preview with MediaPipe hand tracking and optionally control the browser simulation."""

import argparse
import os
import subprocess
import sys
from time import perf_counter_ns, sleep

# The bundled OpenCV Qt plugin may not include Wayland support. Use XWayland
# when available, while allowing an explicit QT_QPA_PLATFORM override.
if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from gesture_threshold import GestureThresholds, threshold_argument
from hand_tracker import HandTracker, draw_combined_surface
from latency_metrics import LatencyCsvRecorder


def open_simulation_link(address, on_sent=None):
    from simulation_link import SimulationLink

    try:
        return SimulationLink(
            address,
            on_event=lambda text: print(text, file=sys.stderr),
            on_sent=on_sent,
        )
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

    def __init__(self, width, height, framerate, exposure_compensation):
        try:
            self._process = subprocess.Popen(
                [
                    "rpicam-vid",
                    "--timeout",
                    "0",
                    "--nopreview",
                    "--codec",
                    "mjpeg",
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--framerate",
                    str(framerate),
                    "--ev",
                    str(exposure_compensation),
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


def open_camera(camera_index, width, height, framerate, exposure_compensation):
    if camera_index is None:
        return RpicamCamera(width, height, framerate, exposure_compensation)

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
    parser.add_argument("--camera-width", type=int, default=240, help="Pi camera width")
    parser.add_argument("--camera-height", type=int, default=180, help="Pi camera height")
    parser.add_argument("--camera-fps", type=float, default=30, help="Pi camera frame rate")
    parser.add_argument(
        "--camera-ev",
        type=float,
        default=0.0,
        help="Pi camera exposure compensation (EV)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run tracking without opening a preview window",
    )
    parser.add_argument(
        "--sim",
        metavar="HOST",
        default="192.168.178.100",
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
    parser.add_argument(
        "--require-gesture",
        action="store_true",
        help="Exit with an error if the gesture model could not be loaded",
    )
    parser.add_argument(
        "--metrics-csv",
        metavar="FILE",
        help="Append per-frame timings through completed websocket send to this CSV",
    )
    parser.add_argument(
        "--session-label",
        default="unspecified",
        help="Label stored in latency CSV rows, e.g. vnc or headless",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=5.0,
        help="Do not record measurements during this startup warm-up period",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        help="Stop after this many seconds of measurement, excluding warm-up",
    )
    args = parser.parse_args()
    if args.metrics_csv and not args.sim:
        parser.error("--metrics-csv requires --sim so the websocket send can be measured.")
    if args.metrics_csv and args.no_gesture:
        parser.error("--metrics-csv cannot be used with --no-gesture.")
    if args.require_gesture and args.no_gesture:
        parser.error("--require-gesture cannot be used with --no-gesture.")
    if args.camera_width <= 0 or args.camera_height <= 0 or args.camera_fps <= 0:
        parser.error("Camera width, height, and frame rate must be positive.")
    if args.warmup_seconds < 0:
        parser.error("--warmup-seconds cannot be negative.")
    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive.")

    gesture_thresholds = GestureThresholds(args.gesture_threshold)
    recorder = LatencyCsvRecorder(args.metrics_csv) if args.metrics_csv else None
    link = None
    camera = None

    try:
        link = (
            open_simulation_link(
                args.sim,
                on_sent=recorder.record if recorder is not None else None,
            )
            if args.sim
            else None
        )
        classifier = (
            None
            if args.no_gesture or link is None
            else load_classifier(args.gesture_model)
        )
        if classifier is not None:
            # The simulation may change and save the thresholds.
            link.gesture_thresholds = gesture_thresholds
        if (args.require_gesture or recorder is not None) and classifier is None:
            raise RuntimeError(
                "Gesture recognition is required, but the gesture model could not be loaded."
            )
        if recorder is not None:
            connect_deadline_ns = perf_counter_ns() + 15_000_000_000
            while not link.connected and perf_counter_ns() < connect_deadline_ns:
                sleep(0.05)
            if not link.connected:
                raise RuntimeError(
                    f"Could not connect to the simulation relay at {args.sim} within 15 seconds."
                )

        camera = open_camera(
            args.camera,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            args.camera_ev,
        )
        last_gesture = None
        coordinate_mode = {"value": "relative"}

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

            warmup_end_ns = perf_counter_ns() + int(
                args.warmup_seconds * 1_000_000_000
            )
            measurement_end_ns = (
                None
                if args.duration_seconds is None
                else warmup_end_ns + int(args.duration_seconds * 1_000_000_000)
            )
            frame_id = 0
            while True:
                if measurement_end_ns is not None and perf_counter_ns() >= measurement_end_ns:
                    break

                capture_started_ns = perf_counter_ns()
                ok, frame = camera.read()
                camera_read_finished_ns = perf_counter_ns()
                if not ok:
                    raise RuntimeError("Could not read a frame from the camera.")

                hand_data = tracker.detect(frame)
                hand_detection_finished_ns = perf_counter_ns()
                gesture = classifier.classify(hand_data) if classifier is not None else None
                gesture = gesture_thresholds.apply(gesture)
                gesture_finished_ns = perf_counter_ns()
                frame_id += 1

                display_started_ns = gesture_finished_ns
                if not args.no_display:
                    surface = draw_combined_surface(
                        frame,
                        hand_data,
                        coordinate_mode["value"],
                    )
                    cv2.imshow(window_name, surface)
                    key = cv2.waitKey(1) & 0xFF
                display_finished_ns = perf_counter_ns()

                if link is not None:
                    timing = None
                    if recorder is not None and capture_started_ns >= warmup_end_ns:
                        timing = {
                            "session_label": args.session_label,
                            "display_enabled": not args.no_display,
                            "camera_width": args.camera_width if args.camera is None else "",
                            "camera_height": args.camera_height if args.camera is None else "",
                            "camera_fps": args.camera_fps if args.camera is None else "",
                            "camera_ev": args.camera_ev if args.camera is None else "",
                            "frame_id": frame_id,
                            "hand_detected": hand_data is not None,
                            "gesture": gesture[0] if gesture is not None else "",
                            "gesture_confidence": gesture[1] if gesture is not None else "",
                            "camera_read_ms": (
                                camera_read_finished_ns - capture_started_ns
                            ) / 1_000_000,
                            "hand_detection_ms": (
                                hand_detection_finished_ns - camera_read_finished_ns
                            ) / 1_000_000,
                            "gesture_classification_ms": (
                                gesture_finished_ns - hand_detection_finished_ns
                            ) / 1_000_000,
                            "display_ms": (
                                display_finished_ns - display_started_ns
                            ) / 1_000_000,
                            "capture_started_ns": capture_started_ns,
                        }
                    link.send(hand_data, gesture, timing=timing)
                    if gesture is not None and gesture[0] != last_gesture:
                        last_gesture = gesture[0]
                        print(f"Gesture: {gesture[0]} ({gesture[1]:.0%})", file=sys.stderr)

                if not args.no_display and (key == ord("q") or key == 27):
                    break
                if not args.no_display and key == ord("w"):
                    coordinate_mode["value"] = (
                        "world"
                        if coordinate_mode["value"] == "relative"
                        else "relative"
                    )
    finally:
        if link is not None:
            link.close()
        if camera is not None:
            camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
