"""Tests for simulation_link.py (no camera, MediaPipe or network needed). Run: python -m unittest test_simulation_link"""

import json
import threading
import unittest

from simulation_link import (
    SimulationLink,
    build_message,
    completed_send_timing,
    simulation_url,
)


def hand_data():
    world = [{"x": 0.001 * i + 0.1, "y": -0.002 * i, "z": 0.0005 * i - 0.3} for i in range(21)]
    wrist = world[0]
    relative = [{k: p[k] - wrist[k] for k in "xyz"} for p in world]
    return {
        "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 21,
        "worldLandmarks": world,
        "relativeLandmarks": relative,
        "handedness": "Right",
        "score": 0.98765,
    }


class SimulationUrlTest(unittest.TestCase):
    def test_complete_address(self):
        self.assertEqual(simulation_url("192.168.1.20"), "ws://192.168.1.20:5173/pi")
        self.assertEqual(simulation_url("localhost"), "ws://localhost:5173/pi")
        self.assertEqual(simulation_url("pc.local:8080"), "ws://pc.local:8080/pi")
        self.assertEqual(simulation_url("ws://10.0.0.5:5173/pi"), "ws://10.0.0.5:5173/pi")
        self.assertEqual(simulation_url("ws://10.0.0.5"), "ws://10.0.0.5:5173/pi")

    def test_rejects_unsupported_address(self):
        with self.assertRaises(ValueError):
            simulation_url("wss://example.org/pi")
        with self.assertRaises(ValueError):
            simulation_url("http://localhost:5173")


class BuildMessageTest(unittest.TestCase):
    def test_hand_and_gesture(self):
        message = json.loads(build_message(hand_data(), ("rock", 0.97123)))
        self.assertEqual(message["type"], "hand")
        points = message["hand"]["relativeLandmarks"]
        self.assertEqual(len(points), 21)
        self.assertEqual(points[0], [0.0, 0.0, 0.0])  # wrist is the origin
        self.assertEqual(message["hand"]["handedness"], "Right")
        self.assertEqual(message["hand"]["score"], 0.988)
        self.assertEqual(message["gesture"], {"label": "rock", "score": 0.971})

    def test_no_hand(self):
        self.assertEqual(json.loads(build_message(None)), {"type": "hand", "hand": None, "gesture": None})

    def test_compact(self):
        self.assertLess(len(build_message(hand_data(), ("paper", 1.0))), 1500)

    def test_same_actuators_as_with_world_landmarks(self):
        """The simulation computes the actuators from the wrist-relative, rounded points: must equal the Pi's result."""
        import sys
        from pathlib import Path

        gesture_dir = Path(__file__).resolve().parent.parent / "model" / "gesture"
        sys.path.append(str(gesture_dir))
        from hand_mapping import landmarks_to_actuators

        cases = json.loads((gesture_dir / "hand_mapping_testdata.json").read_text(encoding="utf-8"))["cases"]
        self.assertTrue(cases)
        for case in cases:
            world = [dict(zip("xyz", p)) for p in case["landmarks"]]
            wrist = world[0]
            data = {
                "relativeLandmarks": [{k: p[k] - wrist[k] for k in "xyz"} for p in world],
                "handedness": "Left",
                "score": 1.0,
            }
            sent = json.loads(build_message(data))["hand"]["relativeLandmarks"]
            for a, b in zip(landmarks_to_actuators(case["landmarks"]), landmarks_to_actuators(sent)):
                self.assertAlmostEqual(a, b, delta=0.01)  # rad; rounding to 0.01 mm


class CompletedSendTimingTest(unittest.TestCase):
    def test_measures_queue_wait_and_total_latency(self):
        timing = {
            "capture_started_ns": 1_000_000_000,
            "_queued_ns": 1_002_000_000,
        }

        measured = completed_send_timing(timing, 1_005_000_000)

        self.assertEqual(measured["queue_to_send_ms"], 3.0)
        self.assertEqual(measured["total_capture_to_send_ms"], 5.0)

    def test_send_attaches_queue_timestamp_to_pending_frame(self):
        link = object.__new__(SimulationLink)
        link._condition = threading.Condition()
        link._pending = None
        link.gesture_thresholds = None

        link.send(
            None,
            timing={
                "capture_started_ns": 10,
            },
        )

        message, timing = link._pending
        self.assertIn('"gesture":null', message)
        self.assertGreaterEqual(timing["_queued_ns"], 10)
        self.assertGreaterEqual(timing["queue_ms"], 0)


if __name__ == "__main__":
    unittest.main()
