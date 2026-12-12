"""Confidence threshold of the gesture recognition.

A recognised gesture is only passed on - to the browser simulation, later to the Amazing Hand - if the gesture model is
at least this sure (score >= threshold). Set it at start with ``run_hand_tracking.py --gesture-threshold 0.8``. The
browser simulation shows the value and can change it while running: it sends ``{"type": "gestureThreshold",
"value": 0.7}``, which the relay forwards to the Pi (see simulation_link.py).
"""

import argparse

DEFAULT_THRESHOLD = 0.8  # same as DEFAULT_GESTURE_THRESHOLD in browser-simulation/src/gestureThreshold.js


def parse_threshold(value):
    """Return ``value`` (a number or a text such as ``"0.8"``) as a threshold from 0 to 1, or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"The gesture threshold must be a number from 0 to 1, got {value!r}")
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"The gesture threshold must be a number from 0 to 1, got {value!r}") from None
    if not 0.0 <= threshold <= 1.0:  # also rejects NaN
        raise ValueError(f"The gesture threshold must be from 0 to 1, got {value!r}")
    return threshold


def threshold_argument(text):
    """``type`` for argparse: like ``parse_threshold``, with a readable error message."""
    try:
        return parse_threshold(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


class GestureThreshold:
    """The current threshold, shared by the tracking loop and the simulation link, which changes it on request of the
    simulation (a plain float attribute, so reading and writing it from two threads is safe)."""

    def __init__(self, value=DEFAULT_THRESHOLD):
        self.value = parse_threshold(value)

    def apply(self, gesture):
        """Return the gesture ``(label, score)`` if its score reaches the threshold, otherwise None."""
        if gesture is None or gesture[1] < self.value:
            return None
        return gesture
