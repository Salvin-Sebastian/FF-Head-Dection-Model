#!/data/data/com.termux/files/usr/bin/bash
# Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
# 24/7 YouTube Frame Harvester for Android Termux (uses your home/mobile IP while your PC is OFF).
# Pushes new training_data/youtube/ frames to GitHub, which automatically triggers GitHub Actions
# to train HeadDetectorCNN and push updated models/head_detector.pth.
#
# Usage inside Termux after cloning & adding cookies.txt + git credentials:
#   chmod +x cloud/setup_termux_24x7.sh
#   ./cloud/setup_termux_24x7.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== Installing Termux packages (python, ffmpeg, git, nodejs) ==="
pkg update -y
pkg install -y python ffmpeg git nodejs

pip install --upgrade pip
pip install "yt-dlp[default]>=2025.11.12" opencv-python-headless numpy torch ultralytics

COOKIE_ARG=""
if [ -f "$REPO_DIR/cookies.txt" ]; then
  COOKIE_ARG="--cookies $REPO_DIR/cookies.txt"
fi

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
  echo "Sleeping 2 hours before next harvest..."
  sleep 7200
done
