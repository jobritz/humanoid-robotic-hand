"""Tests for the gesture thresholds (gesture_threshold.py and their use in simulation_link.py); no camera, MediaPipe or
network needed. Run: python -m unittest test_gesture_threshold"""

import argparse
import contextlib
import io
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path

from gesture_threshold import DEFAULT_THRESHOLD, GESTURES, GestureThresholds, parse_threshold, threshold_argument
from simulation_link import SimulationLink, build_message


class ThresholdsTestCase(unittest.TestCase):
    """Gives every test its own file, so that thresholds saved on this device do not matter."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "thresholds.json"

    def thresholds(self, **overrides):
        return GestureThresholds(overrides, self.path)


class ParseTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_threshold("0.8"), 0.8)
        self.assertEqual(parse_threshold(0), 0.0)
        self.assertEqual(parse_threshold(1), 1.0)

    def test_invalid(self):
        for value in ["-0.1", 1.01, "abc", None, math.nan, math.inf, True, [0.5]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_threshold(value)

    def test_command_line_argument(self):
        self.assertEqual(threshold_argument("0.9"), dict.fromkeys(GESTURES, 0.9))
        self.assertEqual(threshold_argument("rock=0.9, paper=0.7"), {"rock": 0.9, "paper": 0.7})
        for text in ["80", "rock", "rock=2", "fist=0.5", "rock=0.9,0.7", "rock=0.9,"]:
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                threshold_argument(text)


class GestureThresholdsTest(ThresholdsTestCase):
    def test_default(self):
        thresholds = self.thresholds()
        self.assertEqual(thresholds.values, dict.fromkeys(GESTURES, DEFAULT_THRESHOLD))
        self.assertEqual(thresholds.saved, thresholds.values)

    def test_apply_uses_the_threshold_of_the_gesture(self):
        thresholds = self.thresholds(rock=0.9, paper=0.6)
        self.assertEqual(thresholds.apply(("rock", 0.9)), ("rock", 0.9))  # "from 90 %" includes 90 %
        self.assertIsNone(thresholds.apply(("rock", 0.89)))
        self.assertEqual(thresholds.apply(("paper", 0.6)), ("paper", 0.6))
        self.assertIsNone(thresholds.apply(("scissors", 0.79)))
        self.assertIsNone(thresholds.apply(None))

    def test_labels_without_own_threshold(self):
        thresholds = self.thresholds(rock=0, paper=0, scissors=0)
        self.assertEqual(thresholds.apply(("nothing", 0.3)), ("nothing", 0.3))
        self.assertIsNone(thresholds.apply(("pointing", 0.79)))  # gesture of another model: default threshold

    def test_saved_values_survive_a_restart(self):
        thresholds = self.thresholds()
        thresholds.update({"rock": 0.55})
        self.assertEqual(thresholds.saved["rock"], DEFAULT_THRESHOLD)
        self.assertEqual(self.thresholds().values["rock"], DEFAULT_THRESHOLD)  # changed, but not saved
        thresholds.save()
        self.assertEqual(thresholds.saved["rock"], 0.55)
        self.assertEqual(self.thresholds().values, {"rock": 0.55, "paper": 0.8, "scissors": 0.8})

    def test_command_line_overrides_saved_values(self):
        thresholds = self.thresholds(rock=0.5, paper=0.5)
        thresholds.save()
        restarted = self.thresholds(rock=0.9)
        self.assertEqual(restarted.values, {"rock": 0.9, "paper": 0.5, "scissors": 0.8})
        self.assertEqual(restarted.saved, {"rock": 0.5, "paper": 0.5, "scissors": 0.8})

    def test_damaged_file_is_ignored(self):
        for text in ["", "no json", "[1]", '{"rock": 7}']:
            with self.subTest(text=text), contextlib.redirect_stderr(io.StringIO()) as output:
                self.path.write_text(text, encoding="utf-8")
                self.assertEqual(self.thresholds().values["rock"], DEFAULT_THRESHOLD)
                self.assertIn("Ignoring saved gesture thresholds", output.getvalue())

    def test_invalid_update_changes_nothing(self):
        thresholds = self.thresholds()
        for values in [None, [0.5], {"rock": 0.5, "paper": 3}, {"fist": 0.5}]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                thresholds.update(values)
        self.assertEqual(thresholds.values, dict.fromkeys(GESTURES, DEFAULT_THRESHOLD))


class FakeWebSocket:
    """Delivers the given texts like websockets' recv(timeout=0), then reports that nothing is waiting."""

    def __init__(self, *texts):
        self.texts = list(texts)

    def recv(self, timeout=None):
        if not self.texts:
            raise TimeoutError
        return self.texts.pop(0)


def offline_link(thresholds=None):
    """A SimulationLink without its connection thread, for testing what it does with sent and received messages."""
    link = object.__new__(SimulationLink)
    link._condition = threading.Condition()
    link._pending = None
    link.events = []
    link._on_event = link.events.append
    link.gesture_thresholds = thresholds
    return link


class SimulationLinkThresholdsTest(ThresholdsTestCase):
    def reported(self, link):
        link.send(None)
        return json.loads(link._pending[0]).get("gestureThresholds")

    def test_only_reported_while_a_gesture_model_runs(self):
        self.assertIsNone(self.reported(offline_link()))
        self.assertNotIn("gestureThresholds", json.loads(build_message(None)))
        self.assertEqual(
            self.reported(offline_link(self.thresholds(rock=0.6))),
            {"values": {"rock": 0.6, "paper": 0.8, "scissors": 0.8}, "saved": dict.fromkeys(GESTURES, 0.8)},
        )

    def test_simulation_changes_and_saves(self):
        link = offline_link(self.thresholds())
        link._drain(FakeWebSocket('{"type":"status","pi":1,"sim":1}', '{"type":"gestureThresholds","values":{"rock":0.55}}'))
        self.assertEqual(self.reported(link)["values"], {"rock": 0.55, "paper": 0.8, "scissors": 0.8})
        self.assertEqual(self.reported(link)["saved"], dict.fromkeys(GESTURES, 0.8))
        self.assertIn("Gesture thresholds set by the simulation: rock 55%, paper 80%, scissors 80%", link.events)
        self.assertFalse(self.path.exists())
        link._drain(FakeWebSocket('{"type":"gestureThresholds","values":{"rock":0.55,"paper":0.9},"save":true}'))
        self.assertEqual(self.reported(link)["saved"], {"rock": 0.55, "paper": 0.9, "scissors": 0.8})
        self.assertEqual(self.thresholds().values, {"rock": 0.55, "paper": 0.9, "scissors": 0.8})

    def test_failed_save_is_reported(self):
        link = offline_link(GestureThresholds(path=self.path.parent / "missing" / "thresholds.json"))
        link._drain(FakeWebSocket('{"type":"gestureThresholds","values":{"rock":0.5},"save":true}'))
        self.assertEqual(self.reported(link)["values"]["rock"], 0.5)  # applies until the restart
        self.assertEqual(self.reported(link)["saved"]["rock"], DEFAULT_THRESHOLD)
        self.assertIn("Could not save the gesture thresholds", link.events[0])

    def test_invalid_messages_change_nothing(self):
        link = offline_link(self.thresholds())
        link._drain(
            FakeWebSocket(
                '{"type":"gestureThresholds","values":{"rock":3},"save":true}',
                '{"type":"gestureThresholds","values":0.5}',
                '{"type":"gestureThresholds"}',
                "[1, 2]",
                "no json",
            )
        )
        self.assertEqual(link.gesture_thresholds.values, dict.fromkeys(GESTURES, DEFAULT_THRESHOLD))
        self.assertFalse(self.path.exists())

    def test_ignored_without_gesture_model(self):
        link = offline_link()
        link._drain(FakeWebSocket('{"type":"gestureThresholds","values":{"rock":0.5}}'))
        self.assertEqual(link.events, [])


if __name__ == "__main__":
    unittest.main()
