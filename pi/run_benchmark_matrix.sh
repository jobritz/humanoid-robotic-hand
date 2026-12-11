#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-headless}"
if [[ "$MODE" != "headless" && "$MODE" != "vnc" ]]; then
    echo "Usage: $0 [headless|vnc]" >&2
    exit 2
fi

PI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$PI_DIR/.." && pwd)"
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
if [[ "$MODE" == "vnc" && -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "The vnc mode needs to be started from a terminal inside the VNC desktop." >&2
    exit 1
fi

mkdir -p "$RESULT_DIR/$RUN_ID"

run_case() {
    local width="$1"
    local height="$2"
    local display_mode="$3"
    local label="${MODE}-${display_mode}-${width}x${height}-30fps"
    local output="$RESULT_DIR/$RUN_ID/${label}.csv"
    local display_args=()

    if [[ "$display_mode" == "headless" ]]; then
        display_args+=(--no-display)
    fi

    echo "Running $label for ${RUN_SECONDS}s after ${WARMUP_SECONDS}s warm-up -> $output"
    "$PYTHON" "$PI_DIR/run_hand_tracking.py" \
        --sim "$SIM_HOST" \
        --require-gesture \
        --metrics-csv "$output" \
        --session-label "$MODE" \
        --camera-width "$width" \
        --camera-height "$height" \
        --camera-fps 30 \
        --camera-ev 0 \
        --warmup-seconds "$WARMUP_SECONDS" \
        --duration-seconds "$RUN_SECONDS" \
        "${display_args[@]}"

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
    run_case "$width" "$height" headless
    if [[ "$MODE" == "vnc" ]]; then
        run_case "$width" "$height" display
    fi
done

echo "Benchmark CSV files: $RESULT_DIR/$RUN_ID"
echo "Checkout: $REPO_DIR"
