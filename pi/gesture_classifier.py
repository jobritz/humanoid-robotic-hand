"""Gesture recognition on the Raspberry Pi with the gesture model from ``model/gesture``.

Uses the very same code path as the browser: 21 hand landmarks -> 8 actuator positions
(``model/gesture/hand_mapping.py``) -> ``gesture.tflite``. The mapping only uses differences between landmarks, so the
wrist-relative landmarks of ``HandTracker`` give the same result as the original world landmarks.
"""

import sys
from pathlib import Path

GESTURE_DIR = Path(__file__).resolve().parent.parent / "model" / "gesture"


class GestureClassifier:
    """Wraps ``model/gesture/predict_gesture.GestureModel``."""

    def __init__(self, model_path=None):
        if str(GESTURE_DIR) not in sys.path:
            sys.path.append(str(GESTURE_DIR))
        from predict_gesture import GestureModel  # needs ai-edge-litert (or TensorFlow), see requirements.txt

        self._model = GestureModel(model_path) if model_path else GestureModel()

    def classify(self, hand_data):
        """Return ``(label, score)`` for ``HandTracker.detect()`` data, or None without a hand."""
        if hand_data is None:
            return None
        # hand_mapping.py expects [x, y, z] lists or objects with .x/.y/.z, HandTracker delivers dicts
        points = [(p["x"], p["y"], p["z"]) for p in hand_data["relativeLandmarks"]]
        return self._model.gesture_from_landmarks(points)
