# Gesture Model

This small model recognizes a hand gesture from the Amazing Hand's eight actuator values. It does not classify camera images directly. You can train it with labeled data recorded in the browser simulation, then use it in the browser or on a Raspberry Pi.

> **Model status:** The model currently in `output/` is a placeholder trained on synthetic poses, not real hand recordings. It is useful for testing the software pipeline, but is not a reliable real-world gesture recognizer.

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
