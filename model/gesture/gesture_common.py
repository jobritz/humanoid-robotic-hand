"""Gemeinsame Festlegungen fuer das Gesten-Modell (Training, Vergleich, Ausfuehrung z. B. auf dem Raspberry Pi).

Eingabe-Varianten (SCRUM-43)
----------------------------
Das Modell gibt es mit zwei verschiedenen Eingaben, beide aus derselben erkannten Hand (MediaPipe-world-landmarks):

  actuators  float32 [1, 8]  - die Stellungen der 8 Aktuatoren der Amazing Hand in rad, in genau der Reihenfolge von
                               ACTUATORS (Namen wie in browser-simulation/public/models/amazing_hand/MuJoCo.xml),
                               berechnet mit hand_mapping.landmarks_to_actuators()
  landmarks  float32 [1, 63] - die 21 Landmarken normiert (Koordinatensystem der Hand, linke Haende gespiegelt),
                               berechnet mit hand_mapping.landmarks_to_features()

Welche Variante ein Modell erwartet, erkennt man an der Eingabegroesse (8 oder 63), Browser und Raspberry Pi
waehlen die Vorverarbeitung danach automatisch.

Output: float32, Form [1, Anzahl Gesten] - Wahrscheinlichkeiten (Softmax, Summe 1), Reihenfolge wie labels.txt
"""

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from hand_mapping import LANDMARK_FEATURES, landmarks_to_actuators, landmarks_to_features

ACTUATORS = [
    "index_flex", "index_abd",
    "middle_flex", "middle_abd",
    "ring_flex", "ring_abd",
    "thumb_flex", "thumb_abd",
]

# Stellbereiche der Aktuatoren in rad (ctrlrange in MuJoCo.xml): Beugung 0..90 Grad, Spreizung -35..35 Grad.
FLEX_RANGE = (0.0, math.pi / 2)
ABD_RANGE = (-math.radians(35), math.radians(35))
RANGES = [FLEX_RANGE if name.endswith("_flex") else ABD_RANGE for name in ACTUATORS]

INPUT_TYPES = {
    "actuators": {"names": ACTUATORS, "title": "Aktuatoren (8 Werte)"},
    "landmarks": {"names": LANDMARK_FEATURES, "title": "Landmarken normiert (63 Werte)"},
}

# Spalten der Browser-Aufnahme (browser-simulation/src/recording.js): Welt-Landmarken in m.
WORLD_COLUMNS = [f"w{axis}{i}" for i in range(21) for axis in "xyz"]

# Neue Aufnahmeserie, wenn zwischen zwei Datensaetzen mehr Zeit vergeht (eine Serie im Browser: 5 Datensaetze/s).
SERIES_GAP_S = 2.0

# Gleiche Gesten-Namen wie das bisherige Bildmodell. Deutsche Namen werden umgesetzt.
LABEL_ALIASES = {
    "stein": "rock", "faust": "rock",
    "papier": "paper", "offen": "paper",
    "schere": "scissors",
    "nichts": "nothing", "keine": "nothing", "none": "nothing",
}


def normalize_label(raw: str) -> str:
    label = raw.strip().lower()
    return LABEL_ALIASES.get(label, label)


def input_type_for_size(size: int) -> str:
    """Eingabegroesse eines Modells -> Variante ('actuators' oder 'landmarks')."""
    for name, spec in INPUT_TYPES.items():
        if len(spec["names"]) == size:
            return name
    sizes = " oder ".join(str(len(s["names"])) for s in INPUT_TYPES.values())
    raise ValueError(f"Eingabegroesse {size} passt zu keiner Variante (erwartet {sizes}).")


def hand_features(world_landmarks, handedness, input_type: str) -> list[float]:
    """Eine erkannte Hand (21 world landmarks + Haendigkeit) -> Eingabe des Modells fuer die gewaehlte Variante."""
    if input_type == "actuators":
        return landmarks_to_actuators(world_landmarks)
    if input_type == "landmarks":
        return landmarks_to_features(world_landmarks, handedness)
    raise ValueError(f"Unbekannte Eingabe-Variante: {input_type}")


@dataclass
class Recordings:
    """Datensaetze aus einer oder mehreren Aufnahme-CSVs, gleiche Reihenfolge in allen Feldern."""
    labels: list[str] = field(default_factory=list)
    handedness: list[str] = field(default_factory=list)   # "Left"/"Right" ("" = unbekannt)
    person: list[str] = field(default_factory=list)       # Spalte "person" ("" = unbekannt)
    series: list[int] = field(default_factory=list)       # laufende Nummer der Aufnahmeserie
    world: list = field(default_factory=list)             # je Datensatz 21 x [x, y, z] oder None
    actuators: list = field(default_factory=list)         # je Datensatz die 8 Werte aus der CSV oder None
    skipped: int = 0

    def __len__(self):
        return len(self.labels)

    def has_world(self) -> bool:
        return all(w is not None for w in self.world)

    def features(self, input_type: str) -> np.ndarray:
        """Eingabe des Modells je Datensatz [N, 8 oder 63]. Die Aktuatoren werden aus den Welt-Landmarken neu
        berechnet (genau wie im Betrieb), nur Dateien ohne Landmarken nehmen die Aktuator-Spalten der CSV."""
        rows = []
        for world, hand, act in zip(self.world, self.handedness, self.actuators):
            if world is not None:
                rows.append(hand_features(world, hand or None, input_type))
            elif input_type == "actuators" and act is not None:
                rows.append(act)
            else:
                raise ValueError("Fuer die Landmarken-Variante braucht jede Zeile die Spalten wx0..wz20.")
        return np.array(rows, dtype=np.float32).reshape(-1, len(INPUT_TYPES[input_type]["names"]))


def _floats(row, columns):
    try:
        values = [float(row[c]) for c in columns]
    except (KeyError, TypeError, ValueError):
        return None
    return values if all(math.isfinite(v) for v in values) else None


def _time(text):
    try:
        return datetime.fromisoformat((text or "").replace("Z", "+00:00"))
    except ValueError:
        return None


def load_recordings(paths, need_world: bool = False) -> Recordings:
    """Liest CSV-Dateien aus der Browser-Aufnahme ("Trainingsdaten aufnehmen").

    Benoetigt: Spalte 'label' und entweder die Welt-Landmarken wx0..wz20 oder die 8 Aktuator-Spalten (aeltere bzw.
    kuenstliche Daten). Optional: handedness, person, timestamp. Zeilen ohne Label oder mit ungueltigen Werten werden
    uebersprungen. need_world=True: nur Zeilen mit Welt-Landmarken (fuer die Landmarken-Variante und den Vergleich).

    Aufnahmeserien: Aufeinanderfolgende Zeilen mit gleicher Geste, Hand und Person und hoechstens SERIES_GAP_S Abstand
    bilden eine Serie. Die Bilder einer Serie sind fast gleich, deshalb wird beim Testen nach Serien aufgeteilt.
    """
    rec = Recordings()
    series = -1
    for path in paths:
        with open(Path(path), newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            columns = set(reader.fieldnames or [])
            has_world = set(WORLD_COLUMNS) <= columns
            has_actuators = set(ACTUATORS) <= columns
            if "label" not in columns or not (has_world or has_actuators):
                raise ValueError(f"{path}: Spalten fehlen, benoetigt werden 'label' und wx0..wz20 oder "
                                 f"{', '.join(ACTUATORS)}")
            if need_world and not has_world:
                raise ValueError(f"{path}: Spalten wx0..wz20 (Welt-Landmarken) fehlen")
            previous = None  # (Schluessel, Zeit) der vorigen gueltigen Zeile dieser Datei
            for row in reader:
                label = normalize_label(row.get("label") or "")
                world = _floats(row, WORLD_COLUMNS) if has_world else None
                actuators = _floats(row, ACTUATORS) if has_actuators else None
                if not label or (world is None and (need_world or actuators is None)):
                    rec.skipped += 1
                    continue
                hand = (row.get("handedness") or "").strip()
                person = (row.get("person") or "").strip()
                time = _time(row.get("timestamp"))
                key = (label, hand, person)
                gap = (time - previous[1]).total_seconds() if time and previous and previous[1] else None
                if previous is None or previous[0] != key or gap is None or gap > SERIES_GAP_S:
                    series += 1
                previous = (key, time)

                rec.labels.append(label)
                rec.handedness.append(hand)
                rec.person.append(person)
                rec.series.append(series)
                rec.world.append(None if world is None else [world[i:i + 3] for i in range(0, 63, 3)])
                rec.actuators.append(actuators)
    return rec


def load_csv(paths, input_type: str = "actuators"):
    """Kurzform: (x [N, 8 oder 63] float32, labels [N] str, Anzahl uebersprungener Zeilen)."""
    rec = load_recordings(paths, need_world=input_type != "actuators")
    return rec.features(input_type), rec.labels, rec.skipped


def read_labels(path) -> list[str]:
    """labels.txt im Format 'Output[i] = name' (wie beim Bildmodell) einlesen."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.split("=", 1)[1].strip() for line in lines if "=" in line]
