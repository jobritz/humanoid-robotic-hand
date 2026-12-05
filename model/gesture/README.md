# Gesture Model

This small model recognizes a hand gesture from the Amazing Hand's eight actuator values. It does not classify camera images directly. You can train it with labeled data recorded in the browser simulation, then use it in the browser or on a Raspberry Pi.

> **Model status:** The model in `output/` was trained on three real hand recordings, `data/gesten_2026-11-28_17-08-06.csv`, `data/gesten_2026-12-05_11-47-57.csv`, and `data/gesten_2026-12-05_11-57-28.csv` (2,443 examples: 765 `scissors`, 621 `rock`, 615 `paper`, and 442 `nothing`). To reproduce it, run `python train_gesture_model.py --data data/gesten_*.csv`. Its validation accuracy is 96.7% (see `output/report.txt`), but the validation examples come from the same recordings, so expect lower accuracy with other hands and conditions. Models trained on only one of the first two recordings reached 82–91% on the other one.
>
> The third recording contains only `nothing` examples. 196 of its rows, in which the index, middle, and ring fingers were all bent at least 75°, were removed: the hand has no little finger, so these shapes produce almost the same actuator values as `rock` and made the model confuse real fists with `nothing`.

## What the model uses

The model takes eight actuator values in radians, in this order:

```text
index_flex, index_abd, middle_flex, middle_abd,
ring_flex, ring_abd, thumb_flex, thumb_abd
```

It outputs a probability for each gesture label in `labels.txt`. Common labels are `rock`, `paper`, `scissors`, and `nothing`.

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

In the browser simulation, use the **Trainingsdaten aufnehmen** section to capture examples for each gesture, then download the CSV file. See the [browser simulation guide](../../browser-simulation/README.md) for how to run the app and record data.

Put the downloaded CSV files in this folder's `data/` directory. Each file needs a `label` column and the eight actuator columns listed above. Other columns, such as timestamps and hand landmarks, are ignored.

Record examples of every gesture you want the model to recognize, including varied examples of `nothing`. A few hundred examples per gesture, recorded under different conditions, are a useful starting point.

## 3. Train the model

With the virtual environment active, run this from `model/gesture/`:

```sh
python train_gesture_model.py --data data/*.csv
```

On Windows PowerShell, use:

```powershell
python train_gesture_model.py --data (Get-ChildItem data\*.csv)
```

You can also list CSV files individually after `--data`. By default, training writes to `output/` and replaces the model there. To keep the current model, choose another output directory with `--out`, for example:

```sh
python train_gesture_model.py --data data/*.csv --out test_output
```

Training creates:

- `gesture.tflite` — the model
- `labels.txt` — the label for each output
- `report.txt` — dataset counts and validation results

The validation score is only a guide: recordings made close together can be very similar, so it may overestimate performance on new hands or conditions.

## 4. Test the model

Predict a gesture from eight actuator values:

```sh
python predict_gesture.py 1.57 0 1.57 0 1.57 0 1.57 0
```

Evaluate the model against labeled rows in a recording:

```sh
python predict_gesture.py --model test_output/gesture.tflite --csv data/your-recording.csv
```

To try the model in the browser, run the browser simulation and use the gesture model controls. The model in `output/` is offered automatically. For Raspberry Pi setup, see the [Pi README](../../pi/README.md).
