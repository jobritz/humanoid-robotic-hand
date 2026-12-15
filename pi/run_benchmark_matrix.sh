#!/usr/bin/env bash
set -euo pipefail

MODE="headless"
if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 <gesture-model-path>" >&2
    exit 2
fi
MODEL_PATH="$1"

PI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$PI_DIR/.." && pwd)"
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Gesture model not found: $MODEL_PATH" >&2
    exit 1
fi
MODEL_NAME="$(basename "$(dirname "$MODEL_PATH")")"
PYTHON="$PI_DIR/.venv/bin/python"
SIM_HOST="${SIM_HOST:-192.168.178.100}"
RUN_SECONDS="${RUN_SECONDS:-60}"
WARMUP_SECONDS="${WARMUP_SECONDS:-5}"
RESULT_DIR="${RESULT_DIR:-$HOME/hand-tracking-benchmarks}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found at $PYTHON; create it with uv first." >&2
    exit 1
fi
mkdir -p "$RESULT_DIR/$RUN_ID"

run_case() {
    local width="$1"
    local height="$2"
    local fps="$3"
    local label="${MODE}-${MODEL_NAME}-${width}x${height}-${fps}fps"
    local output="$RESULT_DIR/$RUN_ID/${label}.csv"

    echo "Running $label for ${RUN_SECONDS}s after ${WARMUP_SECONDS}s warm-up -> $output"
    "$PYTHON" "$PI_DIR/run_hand_tracking.py" \
        --sim "$SIM_HOST" \
        --require-gesture \
        --gesture-model "$MODEL_PATH" \
        --metrics-csv "$output" \
        --session-label "${MODE}-${MODEL_NAME}" \
        --camera-width "$width" \
        --camera-height "$height" \
        --camera-fps "$fps" \
        --camera-ev 0 \
        --warmup-seconds "$WARMUP_SECONDS" \
        --duration-seconds "$RUN_SECONDS" \
        --no-display

    local counts
    counts="$("$PYTHON" -c 'import csv, sys; rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8"))); print(len(rows), sum(bool(row["gesture"]) for row in rows))' "$output")"
    local row_count gesture_count
    read -r row_count gesture_count <<< "$counts"
    if (( row_count == 0 )); then
        echo "No completed websocket sends were recorded. Check the simulation connection." >&2
        exit 1
    fi
    if (( gesture_count == 0 )); then
        echo "No gesture was recognized during $label. Hold a clearly visible hand in front of the camera and retry." >&2
        exit 1
    fi
    echo "Recorded $row_count completed sends, including $gesture_count recognized gestures."
}

for profile in "640 480" "1280 720" "1920 1080"; do
    read -r width height <<< "$profile"
    for fps in 15 30 60; do
        run_case "$width" "$height" "$fps"
    done
done

echo "Benchmark CSV files: $RESULT_DIR/$RUN_ID"
echo "Checkout: $REPO_DIR"
