#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/jobritz/humanoid-robotic-hand.git"
SCRIPT_REPO_DIR="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel 2>/dev/null || true)"
REPO_DIR="${REPO_DIR:-${SCRIPT_REPO_DIR:-$HOME/Git/humanoid-robotic-hand}}"
SIM_HOST="${SIM_HOST:-192.168.178.100}"
CAMERA_WIDTH="${CAMERA_WIDTH:-240}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-180}"
CAMERA_FPS="${CAMERA_FPS:-30}"
GESTURE_MODEL="${GESTURE_MODEL:-../model/gesture/output/actuators/gesture.tflite}"

if ! git -C "$REPO_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
    mkdir -p "$(dirname "$REPO_DIR")"
    echo "Checking out $REPO_URL into $REPO_DIR"
    git clone "$REPO_URL" "$REPO_DIR"
else
    origin="$(git -C "$REPO_DIR" remote get-url origin)"
    if [[ "$origin" != "$REPO_URL" ]]; then
        echo "The checkout at $REPO_DIR has unexpected origin: $origin" >&2
        exit 1
    fi
    echo "Using existing repository checkout at $REPO_DIR"
fi

PI_DIR="$REPO_DIR/pi"
PYTHON="$PI_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    UV_BIN="$(command -v uv || true)"
    if [[ -z "$UV_BIN" && -x "$HOME/.local/bin/uv" ]]; then
        UV_BIN="$HOME/.local/bin/uv"
    fi
    if [[ -z "$UV_BIN" ]]; then
        echo "uv was not found. Install uv for this user before starting hand tracking." >&2
        exit 1
    fi
    "$UV_BIN" python install 3.12
    "$UV_BIN" venv --python 3.12 "$PI_DIR/.venv"
    "$UV_BIN" pip install --python "$PYTHON" -r "$PI_DIR/requirements.txt"
fi

"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

cd "$PI_DIR"
exec "$PYTHON" "$PI_DIR/run_hand_tracking.py" \
    --no-display \
    --sim "$SIM_HOST" \
    --camera-width "$CAMERA_WIDTH" \
    --camera-height "$CAMERA_HEIGHT" \
    --camera-fps "$CAMERA_FPS" \
    --gesture-model "$GESTURE_MODEL" \
    --require-gesture \
    "$@"
