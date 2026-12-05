"""
Gesten-Modell ausfuehren: Hand rein, erkannte Geste raus.

Funktioniert mit beiden Eingabe-Varianten (siehe gesture_common.py). Welche ein Modell erwartet, wird an der
Eingabegroesse erkannt: 8 = Aktuator-Stellungen, 63 = normierte Landmarken.

Laeuft mit TensorFlow oder - z. B. auf dem Raspberry Pi - nur mit dem kleinen Paket ai-edge-litert.

Beispiele:
  python predict_gesture.py --csv data/aufnahme.csv                             # alle Zeilen, mit Label: Genauigkeit
  python predict_gesture.py --model output/actuators/gesture.tflite --csv data/aufnahme.csv
  python predict_gesture.py --model output/actuators/gesture.tflite 1.57 0 1.57 0 1.57 0 1.57 0   # 8 Werte in rad
"""

import argparse
from pathlib import Path

import numpy as np

from gesture_common import INPUT_TYPES, hand_features, input_type_for_size, load_csv, read_labels

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "output" / "landmarks" / "gesture.tflite"  # Standard seit SCRUM-43 (Aktuatoren: output/actuators)


def load_interpreter(model_path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import warnings
        import tensorflow as tf
        warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


class GestureModel:
    """Kleine Huelle um das TFLite-Modell, zum Einbinden in eigenen Code."""

    def __init__(self, model_path=DEFAULT_MODEL, labels_path=None):
        model_path = Path(model_path)
        self.labels = read_labels(Path(labels_path) if labels_path else model_path.with_name("labels.txt"))
        self.interp = load_interpreter(model_path)
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.input_size = int(self.inp["shape"][-1])
        self.input_type = input_type_for_size(self.input_size)  # 'actuators' oder 'landmarks'

    def predict(self, values) -> np.ndarray:
        """values: Eingabe des Modells (8 Aktuator-Stellungen bzw. 63 normierte Landmarken) -> Wahrscheinlichkeit
        je Geste."""
        x = np.asarray(values, dtype=np.float32).reshape(1, self.input_size)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        return self.interp.get_tensor(self.out["index"])[0].copy()

    def gesture(self, values) -> tuple[str, float]:
        scores = self.predict(values)
        best = int(scores.argmax())
        return self.labels[best], float(scores[best])

    def features(self, world_landmarks, handedness=None) -> list[float]:
        """21 MediaPipe-world-landmarks (+ Haendigkeit "Left"/"Right") -> Eingabe passend zu diesem Modell."""
        return hand_features(world_landmarks, handedness, self.input_type)

    def gesture_from_landmarks(self, world_landmarks, handedness=None) -> tuple[str, float]:
        """Direkt aus den 21 MediaPipe-world-landmarks (z. B. result.hand_world_landmarks[0] auf dem Raspberry Pi,
        auch relativ zum Handgelenk). Die Haendigkeit (result.handedness[0][0].category_name) braucht nur das
        Landmarken-Modell, um linke Haende zu spiegeln."""
        return self.gesture(self.features(world_landmarks, handedness))


def main():
    p = argparse.ArgumentParser(description="Erkennt die Geste mit dem Gesten-Modell.")
    p.add_argument("values", type=float, nargs="*", help="Eingabe des Modells (8 bzw. 63 Werte)")
    p.add_argument("--csv", type=Path, help="CSV aus der Browser-Aufnahme statt Einzelwerten")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()

    model = GestureModel(args.model)
    print(f"Modell: {args.model} ({INPUT_TYPES[model.input_type]['title']})")
    if args.csv:
        x, names, skipped = load_csv([args.csv], model.input_type)
        known = [n in model.labels for n in names]
        pred = [model.gesture(row)[0] for row in x]
        correct = sum(p == n for p, n, k in zip(pred, names, known) if k)
        print(f"{len(x)} Datensaetze mit Label ausgewertet ({skipped} uebersprungen)")
        if any(known):
            print(f"Richtig erkannt: {correct}/{sum(known)} ({correct / sum(known):.1%})")
        return
    if len(args.values) != model.input_size:
        p.error(f"Das Modell erwartet genau {model.input_size} Werte.")
    scores = model.predict(args.values)
    for label, s in sorted(zip(model.labels, scores), key=lambda t: -t[1]):
        print(f"{label:<10} {s:6.1%}")


if __name__ == "__main__":
    main()
