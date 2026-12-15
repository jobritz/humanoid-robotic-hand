#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
    echo "Run this installer as the regular Raspberry Pi user, not as root." >&2
    exit 1
fi

PI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(git -C "$PI_DIR/.." rev-parse --show-toplevel)"
SERVICE_FILE="/etc/systemd/system/humanoid-hand-tracking.service"
CONFIG_FILE="/etc/default/humanoid-hand-tracking"
BOOTSTRAP="/usr/local/bin/humanoid-hand-tracking-bootstrap.sh"
USER_NAME="$(id -un)"

systemd_quote() {
    local value="$1"
    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "$value"
}

sudo install -m 0755 "$PI_DIR/start_hand_tracking.sh" "$BOOTSTRAP"
if ! sudo test -e "$CONFIG_FILE"; then
    sudo install -m 0640 /dev/null "$CONFIG_FILE"
    sudo tee "$CONFIG_FILE" >/dev/null <<EOF
# Environment for humanoid-hand-tracking.service. Edit with sudoedit, then restart the service.
HOME=$(systemd_quote "$HOME")
REPO_DIR=$(systemd_quote "$REPO_DIR")
SIM_HOST="192.168.178.100"
CAMERA_WIDTH="240"
CAMERA_HEIGHT="180"
CAMERA_FPS="30"
GESTURE_MODEL="../model/gesture/output/actuators/gesture.tflite"
PATH=$(systemd_quote "$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
EOF
fi

if ! sudo grep -q '^CAMERA_WIDTH=' "$CONFIG_FILE"; then
    echo 'CAMERA_WIDTH="240"' | sudo tee -a "$CONFIG_FILE" >/dev/null
fi
if ! sudo grep -q '^CAMERA_HEIGHT=' "$CONFIG_FILE"; then
    echo 'CAMERA_HEIGHT="180"' | sudo tee -a "$CONFIG_FILE" >/dev/null
fi
if ! sudo grep -q '^CAMERA_FPS=' "$CONFIG_FILE"; then
    echo 'CAMERA_FPS="30"' | sudo tee -a "$CONFIG_FILE" >/dev/null
fi
if ! sudo grep -q '^GESTURE_MODEL=' "$CONFIG_FILE"; then
    echo 'GESTURE_MODEL="../model/gesture/output/actuators/gesture.tflite"' | sudo tee -a "$CONFIG_FILE" >/dev/null
fi

sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=Humanoid robotic hand tracking
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$USER_NAME
EnvironmentFile=$CONFIG_FILE
WorkingDirectory=$HOME
ExecStart=$BOOTSTRAP
Restart=on-failure
RestartSec=10
KillSignal=SIGINT
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable humanoid-hand-tracking.service
sudo systemctl restart humanoid-hand-tracking.service
echo "Service enabled and restarted. Configure it in $CONFIG_FILE."
echo "Check it with: sudo systemctl status humanoid-hand-tracking.service"
