"""
Prueft, dass hand_mapping.py die erwarteten Werte liefert (hand_mapping_testdata.json).
Dieselbe Datei prueft browser-simulation/test/handMapping.test.js (npm test) - so rechnen Browser und
Raspberry Pi nachweislich gleich. Geprueft werden beide Eingaben des Gesten-Modells: die 8 Aktuator-Stellungen und
die 63 normierten Landmarken.

  python test_hand_mapping.py                          # pruefen
  python test_hand_mapping.py --regenerate daten.csv   # Testdaten neu erzeugen (nur nach gewollter Aenderung!)
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from hand_mapping import MIRRORED_HANDEDNESS, landmarks_to_actuators, landmarks_to_features

HERE = Path(__file__).resolve().parent
TESTDATA = HERE / "hand_mapping_testdata.json"
TOLERANCE = 1e-9


def regenerate(csv_path: Path, count: int):
    """Waehlt gleichmaessig verteilt Datensaetze aus, je zur Haelfte linke und rechte Hand (soweit vorhanden)."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_hand = {}
    for row in rows:
        by_hand.setdefault(row.get("handedness") or "Right", []).append(row)
    per_hand = max(1, count // len(by_hand))
    cases = []
    for hand, hand_rows in sorted(by_hand.items()):
        step = max(1, len(hand_rows) // per_hand)
        for row in hand_rows[::step][:per_hand]:
            lm = [[float(row[f"w{a}{i}"]) for a in "xyz"] for i in range(21)]
            cases.append({"handedness": hand, "landmarks": lm, "actuators": landmarks_to_actuators(lm),
                          "features": landmarks_to_features(lm, hand)})
    TESTDATA.write_text(json.dumps({"tolerance": TOLERANCE, "cases": cases}, indent=1) + "\n")
    print(f"{len(cases)} Testfaelle -> {TESTDATA.name}")


def worst(got, expected):
    return max(abs(g - e) for g, e in zip(got, expected))


def check() -> bool:
    data = json.loads(TESTDATA.read_text())
    tol = data["tolerance"]
    worst_act = worst_feat = worst_mirror = worst_moved = 0.0
    for case in data["cases"]:
        lm, hand = case["landmarks"], case["handedness"]
        worst_act = max(worst_act, worst(landmarks_to_actuators(lm), case["actuators"]))
        features = landmarks_to_features(lm, hand)
        worst_feat = max(worst_feat, worst(features, case["features"]))
        # Gespiegelte Hand mit umgekehrter Haendigkeit = gleiche Merkmale (linke und rechte Hand sehen gleich aus)
        other = "Right" if hand == MIRRORED_HANDEDNESS else MIRRORED_HANDEDNESS
        mirrored = [[-x, y, z] for x, y, z in lm]
        worst_mirror = max(worst_mirror, worst(landmarks_to_features(mirrored, other), features))
        # Verschoben, gedreht (90 Grad um z) und doppelt so gross = gleiche Merkmale
        moved = [[-2 * y + 0.3, 2 * x - 0.1, 2 * z + 0.5] for x, y, z in lm]
        worst_moved = max(worst_moved, worst(landmarks_to_features(moved, hand), features))
    results = [("Aktuatoren", worst_act, tol), ("normierte Landmarken", worst_feat, tol),
               ("gespiegelte Hand", worst_mirror, 1e-9), ("verschoben/gedreht/skaliert", worst_moved, 1e-9)]
    ok = True
    print(f"{len(data['cases'])} Testfaelle "
          f"({', '.join(sorted({c['handedness'] for c in data['cases']}))} Hand):")
    for name, value, limit in results:
        good = value <= limit and not math.isnan(value)
        ok &= good
        print(f"  {name:<28} groesste Abweichung {value:.2e}: {'OK' if good else 'FEHLER'}")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regenerate", type=Path, metavar="CSV", help="CSV mit Spalten wx0..wz20 (und handedness)")
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    if args.regenerate:
        regenerate(args.regenerate, args.count)
    sys.exit(0 if check() else 1)
