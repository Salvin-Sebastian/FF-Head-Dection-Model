#!/usr/bin/env bash
# Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
# Sets up 24/7 background YouTube harvesting & HeadDetectorCNN training on any Ubuntu/Debian Cloud VM
# (Oracle Cloud Free Tier, Google Cloud VM, AWS EC2, or VPS) so training continues while your laptop is OFF.
#
# Usage on your Cloud VM inside the repo folder:
#   chmod +x cloud/setup_cloud_vm_24x7.sh
#   ./cloud/setup_cloud_vm_24x7.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== Installing system dependencies (ffmpeg, python3-venv, nodejs) ==="
sudo apt-get update
sudo apt-get install -y ffmpeg python3-venv git nodejs

echo "=== Creating virtual environment & installing headless training deps ==="
python3 -m venv "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/pip" install --upgrade pip
"$REPO_DIR/.venv/bin/pip" install --extra-index-url https://download.pytorch.org/whl/cpu -r "$REPO_DIR/requirements-train.txt"

SERVICE_FILE="/etc/systemd/system/ff-youtube-trainer.service"
CURRENT_USER="$(whoami)"

echo "=== Installing 24/7 systemd service: $SERVICE_FILE ==="
sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=FF AimAssist 24/7 YouTube Head Detector Trainer
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$CURRENT_USER
WorkingDirectory=$REPO_DIR
Environment="PATH=$REPO_DIR/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=$REPO_DIR/.venv/bin/python -u $REPO_DIR/youtube_train.py --loop --max-videos 4 --clip-seconds 60 --segments-per-video 3 --epochs 20 --interval-min 60 --max-stored-frames 260
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable ff-youtube-trainer.service
sudo systemctl restart ff-youtube-trainer.service

echo ""
echo "24/7 trainer service started! It will keep running even when your laptop is powered OFF."
echo "Check live logs with: sudo journalctl -u ff-youtube-trainer.service -f"
