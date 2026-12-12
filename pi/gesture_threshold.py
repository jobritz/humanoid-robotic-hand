"""Confidence thresholds of the gesture recognition, one per gesture.

A recognised gesture is only passed on - to the browser simulation, later to the Amazing Hand - if the gesture model is
at least as sure as the threshold of this gesture (score >= threshold). "nothing" needs no threshold: it triggers
nothing.

The browser simulation shows the values and can change them while running (see simulation_link.py). "Save" in the
simulation also writes them to ``SAVE_FILE`` on the Pi, so they still apply after a restart. At start, a value comes
from ``run_hand_tracking.py --gesture-threshold``, otherwise from the file, otherwise it is ``DEFAULT_THRESHOLD``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Same gestures and default as in browser-simulation/src/gestureThreshold.js
GESTURES = ("rock", "paper", "scissors")
NO_GESTURE = "nothing"
DEFAULT_THRESHOLD = 0.8

SAVE_FILE = Path(__file__).resolve().parent / "gesture_thresholds.json"


def parse_threshold(value):
    """Return ``value`` (a number or a text such as ``"0.8"``) as a threshold from 0 to 1, or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"A gesture threshold must be a number from 0 to 1, got {value!r}")
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"A gesture threshold must be a number from 0 to 1, got {value!r}") from None
    if not 0.0 <= threshold <= 1.0:  # also rejects NaN
        raise ValueError(f"A gesture threshold must be from 0 to 1, got {value!r}")
    return threshold


def parse_thresholds(values):
    """Check a dict ``{gesture: threshold}``, which may leave out gestures; raise ValueError if anything is invalid."""
    if not isinstance(values, dict):
        raise ValueError(f"Expected thresholds by gesture, got {values!r}")
    unknown = [gesture for gesture in values if gesture not in GESTURES]
    if unknown:
        raise ValueError(f"Unknown gesture {unknown[0]!r} (known: {', '.join(GESTURES)})")
    return {gesture: parse_threshold(value) for gesture, value in values.items()}


def threshold_argument(text):
    """``type`` for argparse: ``0.9`` for all gestures or ``rock=0.9,paper=0.7`` for single ones."""
    try:
        if "=" not in text:
            return dict.fromkeys(GESTURES, parse_threshold(text))
        pairs = [part.partition("=") for part in text.split(",")]
        return parse_thresholds({gesture.strip(): value for gesture, _, value in pairs})
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


class GestureThresholds:
    """The current thresholds, shared by the tracking loop and the simulation link, which changes them on request of the
    simulation. The dicts are never modified, only replaced as a whole, so using them from two threads is safe."""

    def __init__(self, overrides=None, path=SAVE_FILE):
        self._path = Path(path)
        self.saved = {**dict.fromkeys(GESTURES, DEFAULT_THRESHOLD), **self._read()}  # values after a plain restart
        self.values = {**self.saved, **parse_thresholds(overrides or {})}

    def _read(self):
        try:
            return parse_thresholds(json.loads(self._path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:  # damaged file: must not stop the hand tracking
            print(f"Ignoring saved gesture thresholds in {self._path}: {error}", file=sys.stderr)
            return {}

    def update(self, values):
        """Change the thresholds of the given gestures until the next restart; raise ValueError if one is invalid."""
        self.values = {**self.values, **parse_thresholds(values)}

    def save(self):
        """Write the current values to the file; raise OSError if that fails."""
        values = self.values
        temporary = self._path.with_name(self._path.name + ".tmp")  # a power cut must not leave half a file
        temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self._path)
        self.saved = values

    def apply(self, gesture):
        """Return the gesture ``(label, score)`` if its score reaches the threshold of this gesture, otherwise None."""
        if gesture is None:
            return None
        label, score = gesture
        if label != NO_GESTURE and score < self.values.get(label, DEFAULT_THRESHOLD):
            return None
        return gesture

    def __str__(self):
        return ", ".join(f"{gesture} {value:.0%}" for gesture, value in self.values.items())
