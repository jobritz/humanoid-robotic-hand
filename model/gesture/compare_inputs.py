"""
SCRUM-43: Eingabe-Varianten des Gesten-Modells vergleichen (Aktuatoren vs. Landmarken)
======================================================================================

Trainiert das Gesten-Modell mit denselben Aufnahmen, demselben Netz und derselben Aufteilung, einmal je Eingabe:

  actuators      8 Aktuator-Stellungen in rad (hand_mapping.landmarks_to_actuators) - bisherige Eingabe
  landmarks      21 Landmarken normiert, 63 Werte (hand_mapping.landmarks_to_features)
  landmarks_raw  21 Landmarken nur relativ zum Handgelenk, ohne Drehen/Skalieren/Spiegeln (nur zum Vergleich:
                 zeigt, was die Normierung bringt; laeuft nicht im Browser/auf dem Pi)

Tests (alle mit denselben Datensaetzen fuer jede Variante):
  1. Neue Aufnahmeserien: ganze Serien zum Testen zurueckgelegt, mehrfach mit anderem Zufall (--repeats)
  2. Andere Hand: nur mit der rechten Hand trainiert, mit der linken getestet und umgekehrt
     (Ersatz fuer "fremde Person", solange nur eine Person aufgenommen hat)
  3. Andere Person: mit allen bis auf eine Person trainiert, mit dieser getestet (braucht Spalte "person" mit
     mindestens 2 Personen, in der Browser-Aufnahme Feld "Person")
  4. Wenig Trainingsdaten: wie 1, aber nur mit 10 / 25 / 50 % der Trainingsdaten
  5. Geschwindigkeit und Groesse: Auswertung des TFLite-Modells und Vorverarbeitung je Bild

Kennzahlen: Genauigkeit, Fehlalarme (keine Geste gezeigt, aber eine erkannt), verpasste und verwechselte Gesten,
jeweils ohne und mit Sicherheitsschwelle (--threshold, Geste erst ab dieser Sicherheit, sonst "nothing").

Ergebnis: Tabelle in der Konsole und in output/comparison.md

Beispiel:
  python compare_inputs.py --data data/*.csv
"""

import argparse
import glob
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gesture_common import INPUT_TYPES, load_recordings
from gesture_training import (MIN_PER_CLASS, convert_tflite, metrics, predict, series_split, subsample, time_tflite,
                              train)
from hand_mapping import landmarks_to_actuators, landmarks_to_features

VARIANTS = {
    "actuators": "Aktuatoren (8)",
    "landmarks": "Landmarken normiert (63)",
    "landmarks_raw": "Landmarken roh (63)",
}
SHARES = [0.1, 0.25, 0.5]
CLEAR_DIFF = 0.03  # ab 3 Prozentpunkten Unterschied (in allen Durchlaeufen gleiche Richtung) gilt eine Variante als besser


def raw_landmarks(world) -> list[float]:
    wrist = world[0]
    return [p[k] - wrist[k] for p in world for k in range(3)]


def features(rec, variant: str) -> np.ndarray:
    if variant in INPUT_TYPES:
        return rec.features(variant)
    return np.array([raw_landmarks(w) for w in rec.world], dtype=np.float32)


def preprocess_us(rec, variant: str, n: int = 300) -> float:
    """Mittlere Zeit der Vorverarbeitung je Bild in Python (Landmarken -> Eingabe), in Mikrosekunden."""
    fn = {"actuators": lambda w, h: landmarks_to_actuators(w),
          "landmarks": lambda w, h: landmarks_to_features(w, h),
          "landmarks_raw": lambda w, h: raw_landmarks(w)}[variant]
    rows = list(zip(rec.world, rec.handedness))[:n]
    start = time.perf_counter()
    for w, h in rows:
        fn(w, h)
    return (time.perf_counter() - start) / len(rows) * 1e6


# ---------------------------------------------------------------------------
# Durchlaeufe
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, xs, y, classes, threshold, epochs):
        self.xs, self.y, self.classes, self.threshold, self.epochs = xs, y, classes, threshold, epochs
        self.count = 0

    def run(self, variant, train_idx, test_idx, seed):
        """Trainiert eine Variante und gibt (Kennzahlen ohne Schwelle, mit Schwelle, Modell) zurueck."""
        self.count += 1
        print(f"\r   Training {self.count:>3}: {VARIANTS[variant]:<26}", end="", flush=True)
        x = self.xs[variant]
        model = train(variant, x[train_idx], self.y[train_idx], len(self.classes), seed, epochs=self.epochs)
        scores = predict(model, x[test_idx])
        y = self.y[test_idx]
        return metrics(y, scores, self.classes), metrics(y, scores, self.classes, self.threshold), model


def mean_std(values):
    v = np.array([x for x in values if x == x])  # ohne NaN
    return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))


def pct(values, show_std=True) -> str:
    m, s = mean_std(values)
    if m != m:
        return "-"
    return f"{m:.1%} ± {s:.1%}" if show_std and len(values) > 1 else f"{m:.1%}"


def verdict(a_runs, b_runs, higher_is_better=True, name_a="Aktuatoren", name_b="Landmarken") -> str:
    """Vergleicht zwei Varianten ueber gepaarte Durchlaeufe: deutlich besser nur bei >= 3 Prozentpunkten im Mittel
    und gleicher Richtung in allen Durchlaeufen."""
    diffs = [b - a for a, b in zip(a_runs, b_runs) if a == a and b == b]
    if not diffs:
        return "-"
    d = float(np.mean(diffs)) * (1 if higher_is_better else -1)
    same = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
    if abs(d) >= CLEAR_DIFF and same:
        return f"**{name_b if d > 0 else name_a}** besser ({abs(d) * 100:.1f} Prozentpunkte)"
    return f"gleichauf ({abs(d) * 100:.1f} Prozentpunkte Unterschied)"


def main():
    p = argparse.ArgumentParser(description="Vergleicht die Eingabe-Varianten des Gesten-Modells.")
    p.add_argument("--data", nargs="+", required=True, help="CSV-Datei(en) aus der Browser-Aufnahme (mit wx0..wz20)")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--repeats", type=int, default=5, help="Durchlaeufe mit anderer Aufteilung (Test 1)")
    p.add_argument("--test-share", type=float, default=0.25, help="Anteil der Datensaetze zum Testen (Test 1)")
    p.add_argument("--threshold", type=float, default=0.8, help="Sicherheitsschwelle fuer eine erkannte Geste")
    p.add_argument("--epochs", type=int, default=None, help="Trainingsrunden (Standard wie train_gesture_model.py)")
    p.add_argument("--out", type=Path, default=Path("output") / "comparison.md")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows-Konsole: Umlaute und Pfeile im Bericht

    from gesture_training import DEFAULT_EPOCHS
    epochs = args.epochs or DEFAULT_EPOCHS
    paths = [f for pattern in args.data for f in (sorted(glob.glob(pattern)) or [pattern])]

    print(f"\n1) Lade Daten aus {', '.join(paths)}")
    rec = load_recordings(paths, need_world=True)
    counts = Counter(rec.labels)
    classes = sorted(counts)
    too_few = [c for c in classes if counts[c] < MIN_PER_CLASS]
    if len(classes) < 2 or too_few:
        sys.exit(f"Fehler: Es braucht mindestens 2 Gesten mit je {MIN_PER_CLASS} Datensaetzen.")
    y = np.array([classes.index(n) for n in rec.labels], dtype=np.int64)
    series = np.array(rec.series)
    hands = np.array(rec.handedness)
    persons = np.array(rec.person)
    person_names = sorted({p for p in rec.person if p})
    print(f"   {len(rec)} Datensaetze, {len(set(rec.series))} Aufnahmeserien, {rec.skipped} uebersprungen")
    print("   " + ", ".join(f"{c} {counts[c]}" for c in classes))
    print("   Haende: " + ", ".join(f"{h or '?'} {n}" for h, n in sorted(Counter(rec.handedness).items())))
    print("   Personen: " + (", ".join(f"{p} {np.sum(persons == p)}" for p in person_names) or "keine Angabe"))

    xs = {v: features(rec, v) for v in args.variants}
    runner = Runner(xs, y, classes, args.threshold, epochs)
    results = {v: {} for v in args.variants}  # Variante -> Test -> Liste von (m, m_threshold)
    models = {}

    print(f"\n2) Test 1: neue Aufnahmeserien ({args.repeats} Durchlaeufe)")
    splits = []
    fallback = 0
    for seed in range(args.repeats):
        tr, te, fb = series_split(y, series, args.test_share, np.random.default_rng(seed))
        fallback = max(fallback, fb)
        splits.append((tr, te))
        for v in args.variants:
            m, mt, model = runner.run(v, tr, te, seed)
            results[v].setdefault("series", []).append((m, mt, y[te]))
            if seed == 0:
                models[v] = (model, tr)
    print()

    hand_pairs = [(a, b) for a, b in [("Right", "Left"), ("Left", "Right")]
                  if all(np.any((hands == h) & (y == c)) for h in (a, b) for c in range(len(classes)))]
    if hand_pairs:
        print("\n3) Test 2: andere Hand")
        for a, b in hand_pairs:
            tr, te = np.where(hands == a)[0], np.where(hands == b)[0]
            for v in args.variants:
                m, mt, _ = runner.run(v, tr, te, 0)
                results[v].setdefault("hand", []).append((m, mt, y[te]))
        print()

    person_tests = [pn for pn in person_names
                    if len(person_names) >= 2 and all(np.any((persons != pn) & (y == c)) for c in range(len(classes)))]
    if person_tests:
        print("\n4) Test 3: andere Person")
        for pn in person_tests:
            tr, te = np.where(persons != pn)[0], np.where(persons == pn)[0]
            for v in args.variants:
                m, mt, _ = runner.run(v, tr, te, 0)
                results[v].setdefault("person", []).append((m, mt, y[te]))
        print()

    print("\n5) Test 4: wenig Trainingsdaten")
    curve_runs = splits[:3]
    for share in SHARES:
        for seed, (tr, te) in enumerate(curve_runs):
            small = subsample(y, tr, share, np.random.default_rng(100 + seed))
            for v in args.variants:
                m, mt, _ = runner.run(v, small, te, seed)
                results[v].setdefault(f"share{share}", []).append((m, mt, y[te]))
    print()

    print("\n6) Test 5: Geschwindigkeit und Groesse")
    speed = {}
    for v in args.variants:
        model, tr = models[v]
        tflite = convert_tflite(model)
        speed[v] = {"bytes": len(tflite), "params": model.count_params(),
                    "infer_us": time_tflite(tflite, xs[v][tr]), "prep_us": preprocess_us(rec, v)}

    report = build_report(args, paths, rec, classes, counts, person_names, results, speed, fallback, hand_pairs,
                          person_tests, epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Gespeichert: {args.out.resolve()}")


# ---------------------------------------------------------------------------
# Bericht
# ---------------------------------------------------------------------------

def build_report(args, paths, rec, classes, counts, person_names, results, speed, fallback, hand_pairs,
                 person_tests, epochs) -> str:
    variants = args.variants
    t = args.threshold
    has_nothing = "nothing" in classes

    def col(test, key, with_threshold=False, show_std=True):
        return [pct([r[1 if with_threshold else 0][key] for r in results[v].get(test, [])], show_std)
                for v in variants]

    def runs(v, test, key, with_threshold=False):
        return [r[1 if with_threshold else 0][key] for r in results[v].get(test, [])]

    def table(rows, header=("Kennzahl", *[VARIANTS[v] for v in variants])):
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        return lines

    def test_rows(test):
        rows = [["Genauigkeit", *col(test, "acc")], ["Macro-F1", *col(test, "macro_f1")]]
        if has_nothing:
            rows += [["Fehlalarme (nothing → Geste)", *col(test, "false_alarm")],
                     ["Verpasst (Geste → nothing)", *col(test, "missed")],
                     ["Verwechselt (Geste → andere Geste)", *col(test, "swapped")],
                     [f"Genauigkeit mit Schwelle {t:.0%}", *col(test, "acc", True)],
                     [f"Fehlalarme mit Schwelle {t:.0%}", *col(test, "false_alarm", True)],
                     [f"Verpasst mit Schwelle {t:.0%}", *col(test, "missed", True)]]
        return rows

    hands = Counter(rec.handedness)
    out = [
        "# Vergleich der Eingabe-Varianten des Gesten-Modells",
        "",
        f"Erzeugt mit `python compare_inputs.py` am {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "## Daten",
        "",
        f"- Dateien: {', '.join(f'`{Path(p).name}`' for p in paths)}",
        f"- {len(rec)} Datensätze in {len(set(rec.series))} Aufnahmeserien: "
        + ", ".join(f"{c} {counts[c]}" for c in classes),
        "- Hände: " + ", ".join(f"{h or 'unbekannt'} {n}" for h, n in sorted(hands.items())),
        "- Personen: " + (", ".join(person_names) if person_names else "keine Angabe (Spalte `person` fehlt oder leer)"),
        f"- Netz für alle Varianten gleich: Normalisierung → Dense 32 → Dense 16 → Softmax, {epochs} Trainingsrunden",
        "",
        "## Zusammenfassung",
        "",
        f"Bewertung: Eine Variante gilt als besser, wenn sie im Mittel mindestens {CLEAR_DIFF * 100:.0f} Prozentpunkte vorne liegt "
        "und das in allen Durchläufen. Sonst gleichauf.",
        "",
    ]

    if "actuators" in variants and "landmarks" in variants:
        a, b = "actuators", "landmarks"
        summary = [["Genauigkeit, neue Aufnahmeserien", verdict(runs(a, "series", "acc"), runs(b, "series", "acc"))]]
        if has_nothing:
            summary.append([f"Fehlalarme bei nothing (Schwelle {t:.0%})",
                            verdict(runs(a, "series", "false_alarm", True), runs(b, "series", "false_alarm", True),
                                    higher_is_better=False)])
        if hand_pairs:
            summary.append(["Genauigkeit, andere Hand", verdict(runs(a, "hand", "acc"), runs(b, "hand", "acc"))])
            if has_nothing:
                summary.append([f"Fehlalarme, andere Hand (Schwelle {t:.0%})",
                                verdict(runs(a, "hand", "false_alarm", True), runs(b, "hand", "false_alarm", True),
                                        higher_is_better=False)])
        if person_tests:
            summary.append(["Genauigkeit, andere Person", verdict(runs(a, "person", "acc"), runs(b, "person", "acc"))])
        summary.append([f"Genauigkeit mit {SHARES[0]:.0%} der Trainingsdaten",
                        verdict(runs(a, f"share{SHARES[0]}", "acc"), runs(b, f"share{SHARES[0]}", "acc"))])
        out += table(summary, header=("Kriterium", "Ergebnis (Aktuatoren vs. Landmarken normiert)"))
        out.append("")

    out += ["## Test 1: neue Aufnahmeserien", "",
            f"Ganze Aufnahmeserien (etwa {args.test_share:.0%} der Datensätze je Geste) werden zum Testen zurückgelegt, "
            f"{args.repeats} Durchläufe mit anderer Auswahl. Angabe: Mittelwert ± Streuung.", ""]
    if fallback:
        out += [f"> Achtung: Bei {fallback} Geste(n) gab es nur eine Serie, dort wurde zufällig nach Datensätzen "
                "aufgeteilt. Das macht den Test zu leicht.", ""]
    out += table(test_rows("series")) + [""]

    out += ["## Test 2: andere Hand", ""]
    if hand_pairs:
        out += ["Nur mit einer Hand trainiert, mit der anderen getestet (beide Richtungen). Ersatz für den Test mit "
                "einer fremden Person, solange nur eine Person aufgenommen hat.", ""]
        out += table(test_rows("hand")) + [""]
    else:
        out += ["Nicht möglich: Es braucht Aufnahmen aller Gesten mit linker **und** rechter Hand.", ""]

    out += ["## Test 3: andere Person", ""]
    if person_tests:
        out += [f"Mit allen außer einer Person trainiert, mit dieser getestet ({', '.join(person_tests)}).", ""]
        out += table(test_rows("person")) + [""]
    else:
        out += ["Nicht möglich: Es braucht Aufnahmen von mindestens 2 Personen mit ausgefüllter Spalte `person` "
                "(Feld „Person“ in der Browser-Aufnahme). Das ist der wichtigste Test dafür, ob das Modell fremde Hände "
                "erkennt.", ""]

    out += ["## Test 4: wenig Trainingsdaten", "",
            "Wie Test 1 (erste 3 Aufteilungen), aber nur mit einem Teil der Trainingsdaten. Genauigkeit / Fehlalarme "
            f"mit Schwelle {t:.0%}.", ""]
    rows = []
    for share in [*SHARES, 1.0]:
        test = "series" if share == 1.0 else f"share{share}"
        cells = []
        for v in variants:
            acc = pct(runs(v, test, "acc")[:3], show_std=False)
            fa = pct(runs(v, test, "false_alarm", True)[:3], show_std=False) if has_nothing else "-"
            cells.append(f"{acc} / {fa}")
        rows.append([f"{share:.0%} der Trainingsdaten", *cells])
    out += table(rows, header=("Trainingsdaten", *[VARIANTS[v] for v in variants])) + [""]

    out += ["## Test 5: Geschwindigkeit und Größe", "",
            "Gemessen auf diesem Rechner in Python (TFLite-Interpreter). Auf dem Raspberry Pi etwa 3–10× langsamer, "
            "das Verhältnis bleibt. Zum Vergleich: MediaPipe braucht je Bild etwa 10–50 ms.", ""]
    out += table([
        ["Modellgröße", *[f"{speed[v]['bytes']:,} Byte".replace(",", ".") for v in variants]],
        ["Parameter", *[f"{speed[v]['params']:,}".replace(",", ".") for v in variants]],
        ["Auswertung je Bild", *[f"{speed[v]['infer_us']:.0f} µs" for v in variants]],
        ["Vorverarbeitung je Bild (Python)", *[f"{speed[v]['prep_us']:.0f} µs" for v in variants]],
    ]) + [""]

    out += ["## Verwechslungen (Test 1, alle Durchläufe zusammen, ohne Schwelle)", "",
            "Zeile = tatsächlich, Spalte = erkannt.", ""]
    for v in variants:
        y_all = np.concatenate([r[2] for r in results[v]["series"]])
        p_all = np.concatenate([r[0]["pred"] for r in results[v]["series"]])
        out += [f"**{VARIANTS[v]}**", ""]
        out += table([[c, *[str(int(np.sum((y_all == i) & (p_all == j)))) for j in range(len(classes))]]
                      for i, c in enumerate(classes)], header=("", *classes)) + [""]

    out += ["## Hinweise zur Aussagekraft", "",
            "- Die Ergebnisse gelten nur für diese Aufnahmen. Mit wenigen Personen und Sitzungen sind sie ein Hinweis, "
            "kein Beweis.",
            "- Für die Entscheidung am wichtigsten: Test 3 (andere Person) bzw. ersatzweise Test 2 und die Fehlalarme "
            "bei nothing.",
            "- Zusätzlich live in der Browser-Simulation testen (Bereich „Modellvergleich (live)“), vor allem "
            "schwierige Haltungen und Zwischenstellungen.",
            ""]
    return "\n".join(out)


if __name__ == "__main__":
    main()
