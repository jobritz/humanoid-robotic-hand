# Gesture Model

This small model recognizes a hand gesture (`rock`, `paper`, `scissors`, or `nothing`) from a hand
detected by MediaPipe. It does not classify camera images directly. You train it with labeled data
recorded in the browser simulation, then use it in the browser or on a Raspberry Pi.

The model comes in **two input variants** (SCRUM-43), so their accuracy and speed can be compared:

| Variant | Model input | Calculated by |
| --- | --- | --- |
| `actuators` | 8 actuator positions of the Amazing Hand in radians | `landmarks_to_actuators()` in `hand_mapping.py` |
| `landmarks` | 21 MediaPipe landmarks normalized to the hand (63 values) | `landmarks_to_features()` in `hand_mapping.py` |

Both are calculated from the same MediaPipe world landmarks. The browser and the Pi detect the
variant from the model's input size (8 or 63) and prepare the input automatically.

**Default: the actuator variant** (`output/actuators/gesture.tflite`) is used by the browser,
the Raspberry Pi, and `predict_gesture.py`. The landmark variant remains available as an option. See
[Compare the input variants](#compare-the-input-variants) for the reasons.

> **Model status:** `output/actuators/` and `output/landmarks/` were trained on three real hand
> recordings, `data/gesten_2026-11-28_17-08-06.csv`, `data/gesten_2026-12-05_11-47-57.csv`, and
> `data/gesten_2026-12-05_11-57-28.csv` (2,443 examples: 765 `scissors`, 621 `rock`, 615 `paper`,
> and 442 `nothing`), both with the original procedure (random stratified 80:20 split, early
> stopping, seed 42), so they have seen exactly the same training examples:
>
> - `output/actuators/` is the team's model from `main`, unchanged (validation accuracy 96.7%).
> - `output/landmarks/` was trained the same way (validation accuracy 98.0%):
>   `python train_gesture_model.py --input landmarks --split random --data "data/gesten_*.csv"`
>
> On the same 488 validation examples, the landmark model makes 10 errors and the actuator model 16;
> false alarms with the 80% threshold are 6.8% vs. 8.0% (1 of 88 `nothing` examples is 1.1 points).
> The random split overestimates both, because neighboring frames of a batch end up in training and
> validation. The validation examples also come from the same people and sessions, so expect lower
> accuracy with other hands and conditions (see [Compare the input variants](#compare-the-input-variants)).
>
> The third recording contains only `nothing` examples. 196 of its rows, in which the index, middle,
> and ring fingers were all bent at least 75°, were removed: the Amazing Hand has no little finger, so
> these shapes produce almost the same actuator values as `rock` and made the actuator model confuse
> real fists with `nothing`. The landmark variant does not have this limitation.

## What the model uses

**Actuator variant:** eight actuator positions in radians, in this order:

```text
index_flex, index_abd, middle_flex, middle_abd,
ring_flex, ring_abd, thumb_flex, thumb_abd
```

**Landmark variant:** the 21 world landmarks as `x0, y0, z0, … z20`, transformed into a coordinate
system attached to the hand, so the values depend only on the finger pose and not on where the hand is
or how big it is:

- origin at the wrist (landmark 0)
- `x` points from the wrist to the middle-finger knuckle, `y` across the hand toward the thumb side,
  `z` perpendicular to the palm (the same axes the actuator mapping uses for spreading)
- scaled so that the distance from the wrist to the middle-finger knuckle is 1
- left hands are mirrored (`z` flipped) so that left and right hands look the same; this uses the
  handedness reported by MediaPipe, which the browser, the recordings, and the Pi all provide

The actuator variant loses information: the little finger is missing (the Amazing Hand has none), each
finger is reduced to one bend and one spread value, and values are clipped to the actuator ranges.

Both variants output a probability for each gesture label in `labels.txt`.

`hand_mapping.py` and [`browser-simulation/src/handMapping.js`](../../browser-simulation/src/handMapping.js)
must calculate exactly the same values. Both are checked against `hand_mapping_testdata.json`:

```sh
python test_hand_mapping.py                      # Python (Raspberry Pi)
cd ../../browser-simulation && npm test          # JavaScript (browser)
```

## 1. Set up Python

Use Python 3.10–3.12. From the repository root:

```sh
cd model/gesture
python -m venv .venv
```

Activate the environment and install the dependencies:

```sh
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## 2. Record training data

In the browser simulation, use the **Trainingsdaten aufnehmen** section to capture examples for each
gesture, then download the CSV file. See the [browser simulation guide](../../browser-simulation/README.md)
for how to run the app and record data. Fill in **Person** so the comparison can test with a person
who was not in the training data.

Put the downloaded CSV files in this folder's `data/` directory. Each file needs a `label` column and
the world landmarks `wx0` … `wz20` (with `handedness`). Files without world landmarks can still train
the actuator variant from the eight actuator columns.

Record examples of every gesture, including many different examples of `nothing` (in-between poses,
half gestures, a relaxed hand, a raised index finger, thumbs-up). A few hundred examples per gesture,
from several batches with both hands, different distances, angles, and lighting, are a useful
starting point.

## 3. Train the model

With the virtual environment active, run this from `model/gesture/`:

```sh
python train_gesture_model.py --data "data/gesten_*.csv"                     # actuator variant
python train_gesture_model.py --input landmarks --data "data/gesten_*.csv"   # landmark variant
```

The quotes let the script expand the pattern itself, which also works in Windows PowerShell. You can
also list CSV files individually after `--data`. Training writes to `output/<variant>/` and replaces
the model there. To keep the current model, choose another directory with `--out`.

`--split` chooses how examples are divided into training and test data:

- `series` (default): whole recording batches are held out, fixed number of epochs. Gives an honest
  estimate for new recordings.
- `random`: the original procedure, a random stratified 80:20 split with early stopping (at most 500
  epochs, patience 60). The bundled models were trained this way; its validation score is too
  optimistic.

Training creates:

- `gesture.tflite` — the model
- `labels.txt` — the label for each output
- `report.txt` — dataset counts, test accuracy, false alarms, and the confusion matrix

With `--split series`, the test uses whole recording batches that were not used for training. Samples
within a batch are nearly identical, so a random split makes the result look too good. The score is
still only a guide for new people and conditions.

## 4. Test the model

Predict a gesture from eight actuator values:

```sh
python predict_gesture.py 1.57 0 1.57 0 1.57 0 1.57 0
```

Evaluate a model against labeled rows in a recording:

```sh
python predict_gesture.py --csv data/your-recording.csv                                    # actuator model
python predict_gesture.py --model output/landmarks/gesture.tflite --csv data/your-recording.csv
```

To try the models in the browser, run the browser simulation and use the gesture model controls. All
models in `output/*/` are offered automatically, and **Modellvergleich (live)** runs them side by side
on the same camera frames. For Raspberry Pi setup, see the [Pi README](../../pi/README.md); choose the
model with `--gesture-model`.

## Compare the input variants

`compare_inputs.py` trains both variants (plus raw, unnormalized landmarks as a reference) with the
same recordings, network, and splits, and writes the results to `output/comparison.md`:

```sh
python compare_inputs.py --data "data/gesten_*.csv"
```

It runs these tests (about 7 minutes on a laptop CPU):

1. **New recording batches:** whole batches held out for testing, repeated 5 times with different
   batches.
2. **Other hand:** trained only on the right hand, tested on the left, and vice versa. This stands in
   for an unknown person while only one person has recorded data.
3. **Other person:** trained on all but one person, tested on that person. Needs the `person` column
   with at least two people. This is the most important test for unknown hands.
4. **Little training data:** like test 1, with only 10, 25, and 50% of the training data.
5. **Speed and size:** model size, inference time, and preprocessing time per frame.

Each test reports accuracy, **false alarms** (a gesture recognized although `nothing` was shown),
missed gestures, and swapped gestures, both without and with a confidence threshold (`--threshold`,
default 80%: below that, the result counts as `nothing`). A variant counts as better only if it leads
by at least 3 percentage points on average and in every run.

**Current result** with all three recordings (2,443 samples, see `output/comparison.md`): there is no
clear winner. Accuracy is about the same (new batches: actuators 91.0%, landmarks 88.6%; other hand:
90.5% vs. 91.0%). The actuator variant has fewer false alarms on new batches (16% vs. 26% with the 80%
threshold) and copes better with only 10% of the training data. Raw landmarks are clearly worse, so the
normalization matters. Speed makes no practical difference: both models need microseconds per frame,
while MediaPipe needs milliseconds.

With only the first recording (800 samples), the landmark variant had been ahead. In a direct
comparison of the final models (same training examples, same 488 validation examples), the landmark
model is slightly ahead: 98.0% vs. 96.7% accuracy, 10 vs. 16 errors, 1.8% vs. 4.0% missed gestures,
and 6.8% vs. 8.0% false alarms.

**Decision:** the actuator variant stays the default. Accuracy is about the same, but on unseen
recording batches it raises clearly fewer false alarms (16% vs. 26%), consistently across all runs, and it
copes better with little training data. A false alarm is worse for the win mode than a briefly missed
gesture, because the hand would react although nobody is playing. The actuator variant is also simpler: it
needs no handedness, and the same eight values drive the hand. The landmark variant remains available as an
option, because it keeps the full hand (including the little finger) and can tell shapes such as
thumbs-up apart from `rock`. Check the decision with recordings from a second person (with **Person**
filled in) and such `nothing` shapes in a separate file, then rerun the comparison.
