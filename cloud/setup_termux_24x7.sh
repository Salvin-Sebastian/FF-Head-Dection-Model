#!/data/data/com.termux/files/usr/bin/bash
# Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
# 24/7 YouTube Frame Harvester for Android Termux (uses your home/mobile IP while your PC is OFF).
# Pushes new training_data/youtube/ frames to GitHub, which automatically triggers GitHub Actions
# to train HeadDetectorCNN and push updated models/head_detector.pth.
#
# Quick start inside Termux:
#   pkg update -y && pkg install -y git
#   git clone https://github.com/Salvin-Sebastian/FF-Head-Dection-Model.git
#   cd FF-Head-Dection-Model && chmod +x cloud/setup_termux_24x7.sh && ./cloud/setup_termux_24x7.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== Enabling Termux repos (x11-repo, tur-repo) & installing native binaries ==="
pkg update -y
pkg upgrade -y
pkg install -y x11-repo tur-repo
pkg update -y
pkg install -y python ffmpeg git nodejs dbus python-numpy python-pillow python-psutil opencv-python python-torch python-torchvision

echo "=== Installing Python harvester dependencies ==="
pip install --upgrade pip
pip install "yt-dlp[default]>=2025.11.12" requests pyyaml tqdm
pip install --no-deps ultralytics ultralytics-thop

export YOLO_CONFIG_DIR="$HOME/.config"
export LD_LIBRARY_PATH="${PREFIX:-/data/data/com.termux/files/usr}/lib:${LD_LIBRARY_PATH:-}"

# Copy cookies pushed via ADB if present and not yet copied into repo
STAGED_COOKIES="/sdcard/Download/FF_AimAssist_Setup/cookies.txt"
if [ ! -f "$REPO_DIR/cookies.txt" ] && [ -f "$STAGED_COOKIES" ]; then
  cp "$STAGED_COOKIES" "$REPO_DIR/cookies.txt"
  echo "Loaded cookies.txt from $STAGED_COOKIES"
fi

if ! git config user.name >/dev/null 2>&1; then
  git config user.name "Salvin Sebastian"
fi
if ! git config user.email >/dev/null 2>&1; then
  git config user.email "salvin-sebastian@users.noreply.github.com"
fi

COOKIE_ARG=""
if [ -f "$REPO_DIR/cookies.txt" ]; then
  COOKIE_ARG="--cookies $REPO_DIR/cookies.txt"
fi

echo "=== Testing YOLO + OpenCV + PyTorch imports ==="
python -c "import torch, cv2, numpy; from ultralytics import YOLO; print('Termux stack OK:', torch.__version__, cv2.__version__)"

echo "=== Starting 24/7 Termux YouTube harvest & GitHub sync loop (Ctrl+C to stop) ==="
termux-wake-lock || true

while true; do
  git pull --rebase origin main || true
  python youtube_train.py $COOKIE_ARG --harvest-only --max-videos 4 --clip-seconds 45 --segments-per-video 3 --max-stored-frames 480 || true
  git add -A -- training_data/youtube/ || true
  if ! git diff --cached --quiet; then
    git commit -m "chore(data): 24x7 Termux frame harvest for cloud training"
    git pull --rebase origin main || true
    git push origin main || true
  fi
  echo "Sleeping 2 hours (wall-clock check) before next harvest..."
  NEXT_RUN=$(( $(date +%s) + 7200 ))
  while [ "$(date +%s)" -lt "$NEXT_RUN" ]; do
    sleep 60 || true
  done
done
