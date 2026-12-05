"""Bausteine fuer Training und Vergleich des Gesten-Modells (train_gesture_model.py, compare_inputs.py).

Beide Skripte nutzen genau diese Funktionen, damit sich die Eingabe-Varianten nur in der Eingabe unterscheiden:
gleiches Netz, gleiches Training, gleiche Aufteilung in Trainings- und Testdaten.
"""

import os
import time
import warnings

import numpy as np

from gesture_common import RANGES

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MIN_PER_CLASS = 5           # darunter ist weder Training noch Test sinnvoll
DEFAULT_HIDDEN = [32, 16]   # Neuronen je verdeckter Schicht
DEFAULT_EPOCHS = 150        # feste Anzahl Runden (kein Abbruch anhand der Testdaten, sonst waere der Test geschoent)
RANDOM_SPLIT_EPOCHS = 500   # Verfahren "random" (wie das urspruengliche Training): hoechstens so viele Runden ...
RANDOM_SPLIT_PATIENCE = 60  # ... mit Abbruch, wenn sich die Validierung so viele Runden nicht verbessert
DEFAULT_BATCH = 32
LEARNING_RATE = 3e-3


# ---------------------------------------------------------------------------
# Aufteilung in Trainings- und Testdaten
# ---------------------------------------------------------------------------

def series_split(y: np.ndarray, series: np.ndarray, test_share: float, rng):
    """Pro Geste ganze Aufnahmeserien zum Testen zuruecklegen (etwa test_share der Datensaetze).

    Die Bilder einer Serie sind fast gleich. Laegen Nachbarbilder in Training und Test, waere der Test viel zu leicht.
    Hat eine Geste nur eine Serie, wird bei ihr ersatzweise zufaellig nach Datensaetzen aufgeteilt.
    Gibt (train_idx, test_idx, Anzahl Gesten mit Ersatz-Aufteilung) zurueck."""
    train_idx, test_idx, fallback = [], [], 0
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        ids = rng.permutation(np.unique(series[rows]))
        if len(ids) < 2:
            fallback += 1
            rows = rng.permutation(rows)
            k = max(1, int(round(len(rows) * test_share)))
            test_idx += list(rows[:k])
            train_idx += list(rows[k:])
            continue
        chosen, count = [], 0
        for s in ids[:-1]:  # mindestens eine Serie bleibt fuers Training
            if chosen and count >= test_share * len(rows):
                break
            chosen.append(s)
            count += int(np.sum(series[rows] == s))
        is_test = np.isin(series[rows], chosen)
        test_idx += list(rows[is_test])
        train_idx += list(rows[~is_test])
    return np.array(train_idx), np.array(test_idx), fallback


def stratified_split(y: np.ndarray, val_split: float, rng):
    """Pro Geste den gleichen Anteil zufaellig zum Validieren zuruecklegen (urspruengliches Verfahren, "random").
    Schaetzt die Genauigkeit auf neuen Aufnahmen zu hoch, weil Nachbarbilder in Training und Validierung liegen."""
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = max(1, int(round(len(idx) * val_split)))
        val_idx += list(idx[:k])
        train_idx += list(idx[k:])
    return np.array(train_idx), np.array(val_idx)


def subsample(y: np.ndarray, idx: np.ndarray, share: float, rng):
    """Anteil share der Datensaetze idx, pro Geste gleich viel (fuer den Test "wenig Trainingsdaten")."""
    out = []
    for c in np.unique(y[idx]):
        rows = rng.permutation(idx[y[idx] == c])
        out += list(rows[:max(2, int(round(len(rows) * share)))])
    return np.array(out)


# ---------------------------------------------------------------------------
# Modell und Training
# ---------------------------------------------------------------------------

def input_normalization(input_type: str, x_train: np.ndarray):
    """Mittelwert und Varianz fuer die Normalisierungsschicht (erste Schicht im Modell).

    actuators: fest aus den Stellbereichen (verrutscht nicht bei wenigen oder einseitigen Aufnahmen)
    landmarks: aus den Trainingsdaten (die Koordinaten haben keinen festen Bereich)"""
    if input_type == "actuators":
        lo = np.array([r[0] for r in RANGES], dtype=np.float32)
        hi = np.array([r[1] for r in RANGES], dtype=np.float32)
        return (lo + hi) / 2, ((hi - lo) / 2) ** 2
    std = np.maximum(x_train.std(axis=0), 1e-3)  # Handgelenk ist immer 0, Mittelfinger-Grundgelenk immer (1, 0, 0)
    return x_train.mean(axis=0), std ** 2


def build_model(input_type: str, n_classes: int, x_train: np.ndarray, hidden=DEFAULT_HIDDEN):
    """Kleines vollverbundenes Netz: Normalisierung -> Dense(relu) je hidden -> Softmax."""
    import tensorflow as tf
    from tensorflow.keras import layers as L

    mean, variance = input_normalization(input_type, x_train)
    inp = L.Input((x_train.shape[1],), name=input_type)
    x = L.Normalization(mean=mean, variance=variance, name="normalize")(inp)
    for units in hidden:
        x = L.Dense(units, activation="relu")(x)
        x = L.Dropout(0.1)(x)  # nur im Training aktiv
    out = L.Dense(n_classes, activation="softmax", name="gesture")(x)
    return tf.keras.Model(inp, out)


def train(input_type: str, x_train, y_train, n_classes: int, seed: int, hidden=DEFAULT_HIDDEN,
          epochs=DEFAULT_EPOCHS, batch=DEFAULT_BATCH, validation=None, patience=None):
    """Baut und trainiert ein Modell. Seltene Gesten werden staerker gewichtet.
    validation=(x, y) und patience: Abbruch, sobald sich die Validierung patience Runden nicht verbessert, danach die
    beste Runde behalten (urspruengliches Verfahren "random")."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = build_model(input_type, n_classes, x_train, hidden)
    counts = np.bincount(y_train, minlength=n_classes)
    weights = {i: len(y_train) / (n_classes * max(1, counts[i])) for i in range(n_classes)}
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="sparse_categorical_crossentropy",
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")])
    callbacks = []
    if validation is not None and patience:
        callbacks.append(tf.keras.callbacks.EarlyStopping("val_acc", patience=patience, mode="max",
                                                          restore_best_weights=True))
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch, class_weight=weights, verbose=0,
              validation_data=validation, callbacks=callbacks)
    return model


def predict(model, x) -> np.ndarray:
    return model(np.asarray(x, dtype=np.float32), training=False).numpy()


# ---------------------------------------------------------------------------
# TFLite
# ---------------------------------------------------------------------------

def convert_tflite(model) -> bytes:
    import contextlib
    import io
    import tensorflow as tf
    # Ohne Optimierungen: float32 rein, float32 raus, nur Standard-Operatoren. Die Meldungen des Exports
    # ("Saved artifact at ...") sind fuer uns uninteressant.
    with contextlib.redirect_stdout(io.StringIO()):
        return tf.lite.TFLiteConverter.from_keras_model(model).convert()


def tflite_interpreter(tflite: bytes, show_ops: bool = False):
    import tensorflow as tf
    warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
    kwargs = {}
    if show_ops:  # ohne XNNPACK-Delegate, damit die echten Operatoren sichtbar sind (sonst steht dort nur DELEGATE)
        kwargs["experimental_op_resolver_type"] = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    interp = tf.lite.Interpreter(model_content=tflite, **kwargs)
    interp.allocate_tensors()
    return interp


def run_tflite(tflite: bytes, x: np.ndarray):
    """Fuehrt das TFLite-Modell fuer jede Zeile von x aus. Gibt (scores, input_details, output_details, ops) zurueck."""
    interp = tflite_interpreter(tflite, show_ops=True)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    ops = sorted({op["op_name"] for op in interp._get_ops_details()})
    scores = []
    for row in x:
        interp.set_tensor(inp["index"], row[None].astype(np.float32))
        interp.invoke()
        scores.append(interp.get_tensor(out["index"])[0].copy())
    return np.array(scores), inp, out, ops


def time_tflite(tflite: bytes, x: np.ndarray, runs: int = 2000) -> float:
    """Mittlere Zeit einer Auswertung (set_tensor + invoke + get_tensor) in Mikrosekunden, wie im Betrieb."""
    interp = tflite_interpreter(tflite)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    rows = [r[None].astype(np.float32) for r in x[:50]]
    for r in rows:  # aufwaermen
        interp.set_tensor(inp["index"], r)
        interp.invoke()
    start = time.perf_counter()
    for i in range(runs):
        interp.set_tensor(inp["index"], rows[i % len(rows)])
        interp.invoke()
        interp.get_tensor(out["index"])
    return (time.perf_counter() - start) / runs * 1e6


# ---------------------------------------------------------------------------
# Kennzahlen
# ---------------------------------------------------------------------------

def metrics(y_true: np.ndarray, scores: np.ndarray, classes: list[str], threshold: float = 0.0) -> dict:
    """Kennzahlen fuer die Entscheidung.

    threshold > 0: Eine Geste gilt erst ab dieser Sicherheit als erkannt, sonst als "nothing" (wie ein
    Sicherheitsnetz im Gewinnmodus). Ohne Klasse "nothing" bleibt die Schwelle ohne Wirkung.

    acc          Anteil richtig erkannt
    macro_f1     F1 je Geste gemittelt (jede Geste zaehlt gleich)
    false_alarm  Anteil "nothing"-Datensaetze, bei denen eine Geste erkannt wurde (Fehlalarm)
    missed       Anteil Gesten-Datensaetze, die als "nothing" erkannt wurden (verpasst)
    swapped      Anteil Gesten-Datensaetze, die als andere Geste erkannt wurden (verwechselt)
    """
    pred = scores.argmax(axis=1)
    nothing = classes.index("nothing") if "nothing" in classes else None
    if threshold > 0 and nothing is not None:
        pred = np.where(scores.max(axis=1) >= threshold, pred, nothing)
    f1 = []
    for c in range(len(classes)):
        tp = np.sum((pred == c) & (y_true == c))
        fp = np.sum((pred == c) & (y_true != c))
        fn = np.sum((pred != c) & (y_true == c))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    result = {"acc": float(np.mean(pred == y_true)), "macro_f1": float(np.mean(f1)), "pred": pred}
    if nothing is not None:
        is_nothing, is_gesture = y_true == nothing, y_true != nothing
        result["false_alarm"] = float(np.mean(pred[is_nothing] != nothing)) if is_nothing.any() else float("nan")
        result["missed"] = float(np.mean(pred[is_gesture] == nothing)) if is_gesture.any() else float("nan")
        result["swapped"] = (float(np.mean((pred[is_gesture] != nothing) & (pred[is_gesture] != y_true[is_gesture])))
                             if is_gesture.any() else float("nan"))
    return result


def confusion_text(y_true, y_pred, classes) -> list[str]:
    width = max(8, *(len(c) for c in classes))
    lines = ["Verwechslungsmatrix (Zeile = tatsaechlich, Spalte = erkannt):",
             " " * width + "".join(f"{c:>{width + 1}}" for c in classes)]
    for i, c in enumerate(classes):
        counts = [int(np.sum((y_true == i) & (y_pred == j))) for j in range(len(classes))]
        lines.append(f"{c:<{width}}" + "".join(f"{n:>{width + 1}}" for n in counts))
    return lines
