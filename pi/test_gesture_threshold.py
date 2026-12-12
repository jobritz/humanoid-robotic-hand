"""Tests for the gesture threshold (gesture_threshold.py and its use in simulation_link.py); no camera, MediaPipe or
network needed. Run: python -m unittest test_gesture_threshold"""

import argparse
import json
import math
import threading
import unittest

from gesture_threshold import DEFAULT_THRESHOLD, GestureThreshold, parse_threshold, threshold_argument
from simulation_link import SimulationLink, build_message


class ParseThresholdTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_threshold("0.8"), 0.8)
        self.assertEqual(parse_threshold(0), 0.0)
        self.assertEqual(parse_threshold(1), 1.0)
        self.assertEqual(parse_threshold(0.65), 0.65)

    def test_invalid(self):
        for value in ["-0.1", 1.01, "abc", None, math.nan, math.inf, True, [0.5]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_threshold(value)

    def test_command_line_argument(self):
        self.assertEqual(threshold_argument("0.9"), 0.9)
        with self.assertRaises(argparse.ArgumentTypeError):
            threshold_argument("80")


class GestureThresholdTest(unittest.TestCase):
    def test_default(self):
        self.assertEqual(GestureThreshold().value, DEFAULT_THRESHOLD)

    def test_apply(self):
        threshold = GestureThreshold(0.8)
        self.assertEqual(threshold.apply(("rock", 0.95)), ("rock", 0.95))
        self.assertEqual(threshold.apply(("rock", 0.8)), ("rock", 0.8))  # "from 80 %" includes 80 %
        self.assertIsNone(threshold.apply(("rock", 0.79)))
        self.assertIsNone(threshold.apply(None))

    def test_zero_lets_everything_through(self):
        self.assertEqual(GestureThreshold(0).apply(("nothing", 0.3)), ("nothing", 0.3))


class MessageTest(unittest.TestCase):
    def test_threshold_reported_while_a_gesture_model_runs(self):
        message = json.loads(build_message(None, None, 0.75))
        self.assertEqual(message, {"type": "hand", "hand": None, "gesture": None, "gestureThreshold": 0.75})

    def test_no_threshold_without_gesture_model(self):
        self.assertNotIn("gestureThreshold", json.loads(build_message(None)))


class FakeWebSocket:
    """Delivers the given texts like websockets' recv(timeout=0), then reports that nothing is waiting."""

    def __init__(self, *texts):
        self.texts = list(texts)

    def recv(self, timeout=None):
        if not self.texts:
            raise TimeoutError
        return self.texts.pop(0)


def offline_link():
    """A SimulationLink without its connection thread, for testing what it does with sent and received messages."""
    link = object.__new__(SimulationLink)
    link._condition = threading.Condition()
    link._pending = None
    link.events = []
    link._on_event = link.events.append
    link.gesture_threshold = None
    return link


class SimulationLinkThresholdTest(unittest.TestCase):
    def test_send_reports_the_current_threshold(self):
        link = offline_link()
        link.send(None)
        self.assertNotIn("gestureThreshold", json.loads(link._pending))
        link.gesture_threshold = GestureThreshold(0.6)
        link.send(None)
        self.assertEqual(json.loads(link._pending)["gestureThreshold"], 0.6)

    def test_simulation_changes_the_threshold(self):
        link = offline_link()
        link.gesture_threshold = GestureThreshold(0.8)
        link._drain(FakeWebSocket('{"type":"status","pi":1,"sim":1}', '{"type":"gestureThreshold","value":0.55}'))
        self.assertEqual(link.gesture_threshold.value, 0.55)
        self.assertIn("Gesture threshold set to 55% by the simulation", link.events)
        link.send(None)
        self.assertEqual(json.loads(link._pending)["gestureThreshold"], 0.55)

    def test_invalid_messages_keep_the_threshold(self):
        link = offline_link()
        link.gesture_threshold = GestureThreshold(0.8)
        link._drain(
            FakeWebSocket(
                '{"type":"gestureThreshold","value":3}',
                '{"type":"gestureThreshold","value":"x"}',
                '{"type":"gestureThreshold"}',
                "[1, 2]",
                "no json",
            )
        )
        self.assertEqual(link.gesture_threshold.value, 0.8)

    def test_ignored_without_gesture_model(self):
        link = offline_link()
        link._drain(FakeWebSocket('{"type":"gestureThreshold","value":0.5}'))
        self.assertIsNone(link.gesture_threshold)
        self.assertEqual(link.events, [])


if __name__ == "__main__":
    unittest.main()
