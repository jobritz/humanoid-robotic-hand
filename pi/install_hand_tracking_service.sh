#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
    echo "Run this installer as the regular Raspberry Pi user, not as root." >&2
    exit 1
fi

PI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(git -C "$PI_DIR/.." rev-parse --show-toplevel)"
SERVICE_FILE="/etc/systemd/system/humanoid-hand-tracking.service"
BOOTSTRAP="/usr/local/bin/humanoid-hand-tracking-bootstrap.sh"
USER_NAME="$(id -un)"

sudo install -m 0755 "$PI_DIR/start_hand_tracking.sh" "$BOOTSTRAP"
sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=Humanoid robotic hand tracking
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$USER_NAME
Environment=HOME=$HOME
Environment=REPO_DIR=$REPO_DIR
Environment=SIM_HOST=192.168.178.100
Environment=PATH=$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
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
sudo systemctl enable --now humanoid-hand-tracking.service
echo "Service enabled. Check it with: sudo systemctl status humanoid-hand-tracking.service"
