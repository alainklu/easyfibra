#!/usr/bin/env bash
# Installazione del modulo avatar su Ubuntu x86_64.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Dipendenze di sistema (Ubuntu)"
sudo apt-get update
sudo apt-get install -y \
  python3 python3-venv python3-dev build-essential \
  libgl1 libglib2.0-0 \
  ffmpeg \
  libportaudio2 \
  v4l-utils

echo "==> Virtualenv"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip

echo "==> Dipendenze Python"
pip install -r requirements.txt

echo "==> PyTorch con CUDA (necessario per GAGAvatar; salta se solo CPU)"
if command -v nvidia-smi >/dev/null 2>&1; then
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
else
  echo "    GPU NVIDIA non rilevata: installo PyTorch CPU (solo backend billboard)"
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

echo
echo "Installazione completata."
echo "Prossimi passi:"
echo "  1. bash scripts/download_models.sh   # repo e modelli (GAGAvatar, MediaPipe, Wav2Lip)"
echo "  2. python scripts/generate_avatar.py --image foto.jpg --avatar-id test"
echo "  3. python scripts/run_avatar.py --avatar-id test"
