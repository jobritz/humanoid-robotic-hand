"""
Gesten-Modell trainieren (SCRUM-37, Eingabe-Varianten SCRUM-43)
================================================================

Das Modell erkennt aus einer Hand die Geste. Als Eingabe gibt es zwei Varianten (siehe gesture_common.py):

  --input actuators   8 Aktuator-Stellungen der Amazing Hand in rad (Standard, bisherige Eingabe)
  --input landmarks   21 MediaPipe-Landmarken, normiert auf das Koordinatensystem der Hand (63 Werte)

Welche Variante besser ist, vergleicht compare_inputs.py. Die Vorverarbeitung (Landmarken -> Eingabe) ist nicht im
Modell enthalten, sondern in hand_mapping.py / handMapping.js. Browser und Raspberry Pi erkennen an der
Eingabegroesse (8 oder 63), welche sie anwenden muessen.

Modell: kleines vollverbundenes Netz (MLP), die Normalisierung der Eingabe ist die erste Schicht im Modell.
Export als float32-TFLite: laeuft unveraendert in der Browser-Simulation (LiteRT.js), auf dem PC und auf dem
Raspberry Pi (LiteRT/TensorFlow Lite).

Aufteilung in Training und Test (--split):
  series  ganze Aufnahmeserien zum Testen zurueckgelegt, feste Rundenzahl (Standard). Ehrlicher Wert fuer neue
          Aufnahmen, weil die Bilder einer Serie fast gleich sind.
  random  geschichtete zufaellige 80:20-Aufteilung mit Early Stopping und bis zu 500 Runden (urspruengliches
          Verfahren). Damit sind die mitgelieferten Modelle trainiert (output/actuators vom Team, output/landmarks
          mit gleichem Verfahren und Seed), die Validierung faellt dabei zu optimistisch aus.

Trainingsdaten: CSV-Dateien aus der Browser-Simulation ("Trainingsdaten aufnehmen"). Benoetigt: Spalte 'label' und
die Welt-Landmarken wx0..wz20 (fuer --input actuators reichen auch die 8 Aktuator-Spalten). Getestet wird mit ganzen
Aufnahmeserien, die nicht im Training waren (siehe gesture_training.series_split).

Ergebnis (im Ordner --out, Standard output/<Variante>):
  gesture.tflite  -> das Modell
  labels.txt      -> welche Output-Nummer welche Geste ist
  report.txt      -> Datenmenge, Genauigkeit, Verwechslungsmatrix

Beispiele:
  python train_gesture_model.py --data data/*.csv
  python train_gesture_model.py --input landmarks --data data/*.csv
"""

import argparse
import glob
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from gesture_common import INPUT_TYPES, load_recordings
from gesture_training import (DEFAULT_EPOCHS, DEFAULT_HIDDEN, MIN_PER_CLASS, RANDOM_SPLIT_EPOCHS,
                              RANDOM_SPLIT_PATIENCE, confusion_text, convert_tflite, metrics, predict, run_tflite,
                              series_split, stratified_split, train)


def main():
    p = argparse.ArgumentParser(description="Trainiert das Gesten-Modell.")
    p.add_argument("--data", nargs="+", required=True, help="CSV-Datei(en) aus der Browser-Aufnahme")
    p.add_argument("--input", choices=list(INPUT_TYPES), default="actuators", help="Eingabe-Variante")
    p.add_argument("--out", type=Path, help="Ausgabeordner (Standard: output/<Variante>)")
    p.add_argument("--hidden", type=int, nargs="+", default=DEFAULT_HIDDEN, help="Neuronen je verdeckter Schicht")
    p.add_argument("--split", choices=["series", "random"], default="series",
                   help="Aufteilung in Training und Test (siehe oben)")
    p.add_argument("--epochs", type=int, help=f"Trainingsrunden (Standard: series {DEFAULT_EPOCHS}, "
                   f"random hoechstens {RANDOM_SPLIT_EPOCHS} mit Early Stopping)")
    p.add_argument("--test-share", type=float, default=0.2, help="Anteil der Datensaetze nur zum Testen")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out_dir = args.out or Path("output") / args.input
    names = INPUT_TYPES[args.input]["names"]
    paths = [f for pattern in args.data for f in (sorted(glob.glob(pattern)) or [pattern])]

    print(f"\n1) Lade Daten aus {', '.join(paths)}")
    rec = load_recordings(paths, need_world=args.input != "actuators")
    x = rec.features(args.input)
    counts = Counter(rec.labels)
    print(f"   {len(rec)} Datensaetze mit Label in {len(set(rec.series))} Aufnahmeserien, "
          f"{rec.skipped} ohne Label/ungueltig uebersprungen")
    for name, n in sorted(counts.items()):
        print(f"   {name:<10} {n}")
    classes = sorted(counts)
    too_few = [c for c in classes if counts[c] < MIN_PER_CLASS]
    if len(classes) < 2:
        sys.exit("Fehler: Es braucht Datensaetze fuer mindestens 2 verschiedene Gesten.")
    if too_few:
        sys.exit(f"Fehler: Zu wenige Datensaetze (< {MIN_PER_CLASS}) fuer: {', '.join(too_few)}")
    y = np.array([classes.index(n) for n in rec.labels], dtype=np.int64)

    rng = np.random.default_rng(args.seed)
    if args.split == "series":
        train_idx, test_idx, fallback = series_split(y, np.array(rec.series), args.test_share, rng)
        split_text = "ganze Aufnahmeserien"
        epochs = args.epochs or DEFAULT_EPOCHS
    else:
        train_idx, test_idx = stratified_split(y, args.test_share, rng)
        fallback = 0
        split_text = "zufaellig, nach Gesten geschichtet"
        epochs = args.epochs or RANDOM_SPLIT_EPOCHS
    x_tr, y_tr, x_te, y_te = x[train_idx], y[train_idx], x[test_idx], y[test_idx]
    print(f"   {len(x_tr)} zum Trainieren, {len(x_te)} zum Testen ({split_text})")
    if fallback:
        print(f"   Hinweis: {fallback} Geste(n) mit nur einer Serie, dort zufaellig nach Datensaetzen aufgeteilt")

    early = args.split == "random"
    print(f"\n2) Trainiere ({INPUT_TYPES[args.input]['title']}, {'hoechstens ' if early else ''}{epochs} Runden)")
    model = train(args.input, x_tr, y_tr, len(classes), args.seed, args.hidden, epochs,
                  validation=(x_te, y_te) if early else None, patience=RANDOM_SPLIT_PATIENCE if early else None)
    print(f"   {len(names)} -> {' -> '.join(map(str, args.hidden))} -> {len(classes)}, "
          f"{model.count_params():,} Parameter")
    keras_scores = predict(model, x_te)
    m = metrics(y_te, keras_scores, classes)

    print("\n3) Exportiere als TFLite und pruefe")
    tflite = convert_tflite(model)
    scores, inp, out, ops = run_tflite(tflite, x_te)
    pred = scores.argmax(axis=1)
    tflite_acc = float(np.mean(pred == y_te))
    max_diff = float(np.abs(keras_scores - scores).max())

    problems = []
    if inp["dtype"] != np.float32 or list(inp["shape"]) != [1, len(names)]:
        problems.append(f"Input ist {inp['dtype'].__name__} {list(inp['shape'])}, erwartet float32 [1, {len(names)}]")
    if list(out["shape"]) != [1, len(classes)]:
        problems.append(f"Output hat Form {list(out['shape'])}, erwartet [1, {len(classes)}]")
    if max_diff > 1e-4:
        problems.append(f"TFLite weicht vom Keras-Modell ab (max. {max_diff:.2e})")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gesture.tflite").write_bytes(tflite)
    (out_dir / "labels.txt").write_text("".join(f"Output[{i}] = {c}\n" for i, c in enumerate(classes)))

    input_text = ("float32 [1, 8] in rad: " + ", ".join(names) if args.input == "actuators" else
                  "float32 [1, 63]: 21 Landmarken normiert (hand_mapping.landmarks_to_features), x0, y0, z0 ... z20")
    report = [
        f"Gesten ({len(classes)}): " + ", ".join(f"Output[{i}]={c}" for i, c in enumerate(classes)),
        f"Eingabe ({args.input}): {input_text}",
        f"Daten: {len(x)} Datensaetze ({', '.join(f'{c} {counts[c]}' for c in classes)}) aus "
        f"{', '.join(Path(p).name for p in paths)}",
        f"Aufteilung: {len(x_tr)} Training / {len(x_te)} Test ({split_text}, seed {args.seed}"
        + (f", Early Stopping, Geduld {RANDOM_SPLIT_PATIENCE}" if early else f", {epochs} Runden") + ")",
        f"Testgenauigkeit Keras-Modell: {m['acc']:.1%}",
        f"Testgenauigkeit TFLite-Modell: {tflite_acc:.1%}",
    ]
    if "false_alarm" in m:
        report.append(f"Fehlalarme (nothing als Geste erkannt): {m['false_alarm']:.1%}, "
                      f"verpasste Gesten: {m['missed']:.1%}")
    report += [
        f"Modellgroesse: {len(tflite):,} Bytes",
        f"Operatoren: {', '.join(ops)}",
        "",
        *confusion_text(y_te, pred, classes),
        "",
        "Checks: " + ("alle OK" if not problems else "PROBLEME:\n  - " + "\n  - ".join(problems)),
    ]
    (out_dir / "report.txt").write_text("\n".join(report) + "\n")

    print("\n4) Ergebnis\n   " + "\n   ".join(report))
    print(f"\nDateien in {out_dir.resolve()}: gesture.tflite, labels.txt, report.txt")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
