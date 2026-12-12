# Vergleich der Eingabe-Varianten des Gesten-Modells

Erzeugt mit `python compare_inputs.py` am 2026-12-05 12:52.

## Daten

- Dateien: `gesten_2026-11-28_17-08-06.csv`, `gesten_2026-12-05_11-47-57.csv`, `gesten_2026-12-05_11-57-28.csv`
- 2443 Datensätze in 73 Aufnahmeserien: nothing 442, paper 615, rock 621, scissors 765
- Hände: Left 1050, Right 1393
- Personen: keine Angabe (Spalte `person` fehlt oder leer)
- Netz für alle Varianten gleich: Normalisierung → Dense 32 → Dense 16 → Softmax, 150 Trainingsrunden

## Zusammenfassung

Bewertung: Eine Variante gilt als besser, wenn sie im Mittel mindestens 3 Prozentpunkte vorne liegt und das in allen Durchläufen. Sonst gleichauf.

| Kriterium | Ergebnis (Aktuatoren vs. Landmarken normiert) |
|---|---|
| Genauigkeit, neue Aufnahmeserien | gleichauf (2.4 Prozentpunkte Unterschied) |
| Fehlalarme bei nothing (Schwelle 80%) | **Aktuatoren** besser (9.8 Prozentpunkte) |
| Genauigkeit, andere Hand | gleichauf (0.4 Prozentpunkte Unterschied) |
| Fehlalarme, andere Hand (Schwelle 80%) | gleichauf (5.0 Prozentpunkte Unterschied) |
| Genauigkeit mit 10% der Trainingsdaten | **Aktuatoren** besser (4.1 Prozentpunkte) |

## Test 1: neue Aufnahmeserien

Ganze Aufnahmeserien (etwa 25% der Datensätze je Geste) werden zum Testen zurückgelegt, 5 Durchläufe mit anderer Auswahl. Angabe: Mittelwert ± Streuung.

| Kennzahl | Aktuatoren (8) | Landmarken normiert (63) | Landmarken roh (63) |
|---|---|---|---|
| Genauigkeit | 91.0% ± 1.6% | 88.6% ± 3.3% | 79.2% ± 7.6% |
| Macro-F1 | 89.0% ± 1.5% | 86.4% ± 3.2% | 76.9% ± 8.1% |
| Fehlalarme (nothing → Geste) | 21.9% ± 9.5% | 29.9% ± 11.2% | 36.7% ± 22.4% |
| Verpasst (Geste → nothing) | 6.3% ± 3.3% | 7.9% ± 5.3% | 13.7% ± 5.5% |
| Verwechselt (Geste → andere Geste) | 0.4% ± 0.2% | 0.3% ± 0.3% | 4.1% ± 3.8% |
| Genauigkeit mit Schwelle 80% | 89.8% ± 2.4% | 87.8% ± 3.7% | 77.5% ± 7.9% |
| Fehlalarme mit Schwelle 80% | 16.4% ± 8.1% | 26.2% ± 10.7% | 32.7% ± 19.5% |
| Verpasst mit Schwelle 80% | 8.7% ± 3.9% | 9.4% ± 6.0% | 17.0% ± 6.3% |

## Test 2: andere Hand

Nur mit einer Hand trainiert, mit der anderen getestet (beide Richtungen). Ersatz für den Test mit einer fremden Person, solange nur eine Person aufgenommen hat.

| Kennzahl | Aktuatoren (8) | Landmarken normiert (63) | Landmarken roh (63) |
|---|---|---|---|
| Genauigkeit | 90.5% ± 1.9% | 91.0% ± 0.6% | 77.7% ± 5.1% |
| Macro-F1 | 89.3% ± 2.8% | 89.1% ± 2.3% | 76.9% ± 5.3% |
| Fehlalarme (nothing → Geste) | 21.8% ± 9.6% | 27.1% ± 17.5% | 29.9% ± 0.6% |
| Verpasst (Geste → nothing) | 6.0% ± 0.1% | 5.3% ± 2.9% | 9.6% ± 0.9% |
| Verwechselt (Geste → andere Geste) | 1.0% ± 0.8% | 0.5% ± 0.5% | 10.8% ± 5.6% |
| Genauigkeit mit Schwelle 80% | 88.4% ± 0.1% | 91.1% ± 0.2% | 75.2% ± 5.6% |
| Fehlalarme mit Schwelle 80% | 16.6% ± 8.3% | 21.6% ± 14.1% | 26.2% ± 0.9% |
| Verpasst mit Schwelle 80% | 10.3% ± 2.4% | 6.3% ± 3.2% | 15.5% ± 2.2% |

## Test 3: andere Person

Nicht möglich: Es braucht Aufnahmen von mindestens 2 Personen mit ausgefüllter Spalte `person` (Feld „Person“ in der Browser-Aufnahme). Das ist der wichtigste Test dafür, ob das Modell fremde Hände erkennt.

## Test 4: wenig Trainingsdaten

Wie Test 1 (erste 3 Aufteilungen), aber nur mit einem Teil der Trainingsdaten. Genauigkeit / Fehlalarme mit Schwelle 80%.

| Trainingsdaten | Aktuatoren (8) | Landmarken normiert (63) | Landmarken roh (63) |
|---|---|---|---|
| 10% der Trainingsdaten | 89.6% / 25.7% | 85.5% / 44.5% | 70.3% / 44.5% |
| 25% der Trainingsdaten | 90.0% / 22.6% | 90.3% / 39.7% | 78.1% / 37.3% |
| 50% der Trainingsdaten | 91.0% / 21.4% | 91.1% / 33.0% | 80.9% / 38.3% |
| 100% der Trainingsdaten | 92.0% / 20.3% | 90.6% / 34.4% | 79.5% / 35.9% |

## Test 5: Geschwindigkeit und Größe

Gemessen auf diesem Rechner in Python (TFLite-Interpreter). Auf dem Raspberry Pi etwa 3–10× langsamer, das Verhältnis bleibt. Zum Vergleich: MediaPipe braucht je Bild etwa 10–50 ms.

| Kennzahl | Aktuatoren (8) | Landmarken normiert (63) | Landmarken roh (63) |
|---|---|---|---|
| Modellgröße | 6.136 Byte | 13.640 Byte | 13.648 Byte |
| Parameter | 884 | 2.644 | 2.644 |
| Auswertung je Bild | 3 µs | 4 µs | 3 µs |
| Vorverarbeitung je Bild (Python) | 27 µs | 18 µs | 4 µs |

## Verwechslungen (Test 1, alle Durchläufe zusammen, ohne Schwelle)

Zeile = tatsächlich, Spalte = erkannt.

**Aktuatoren (8)**

|  | nothing | paper | rock | scissors |
|---|---|---|---|---|
| nothing | 507 | 43 | 32 | 70 |
| paper | 38 | 1019 | 1 | 1 |
| rock | 31 | 1 | 1170 | 3 |
| scissors | 200 | 2 | 9 | 1607 |

**Landmarken normiert (63)**

|  | nothing | paper | rock | scissors |
|---|---|---|---|---|
| nothing | 455 | 37 | 73 | 87 |
| paper | 18 | 1035 | 4 | 2 |
| rock | 39 | 1 | 1165 | 0 |
| scissors | 288 | 2 | 3 | 1525 |

**Landmarken roh (63)**

|  | nothing | paper | rock | scissors |
|---|---|---|---|---|
| nothing | 403 | 15 | 57 | 177 |
| paper | 15 | 989 | 6 | 49 |
| rock | 306 | 24 | 834 | 41 |
| scissors | 251 | 38 | 12 | 1517 |

## Hinweise zur Aussagekraft

- Die Ergebnisse gelten nur für diese Aufnahmen. Mit wenigen Personen und Sitzungen sind sie ein Hinweis, kein Beweis.
- Für die Entscheidung am wichtigsten: Test 3 (andere Person) bzw. ersatzweise Test 2 und die Fehlalarme bei nothing.
- Zusätzlich live in der Browser-Simulation testen (Bereich „Modellvergleich (live)“), vor allem schwierige Haltungen und Zwischenstellungen.
