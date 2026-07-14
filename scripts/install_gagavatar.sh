#!/usr/bin/env bash
# Installazione GAGAvatar + tracker su Ubuntu x86 (kiosk).
# Richiede: git, conda o venv GPU con PyTorch CUDA.
set -euo pipefail

OPT_DIR="${OPT_DIR:-/opt}"
GAGA_DIR="${OPT_DIR}/GAGAvatar"
TRACK_DIR="${OPT_DIR}/GAGAvatar_track"

echo "==> Clono GAGAvatar (MIT, NeurIPS 2024)"
if [[ ! -d "$GAGA_DIR" ]]; then
  sudo git clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git "$GAGA_DIR"
else
  echo "    già presente: $GAGA_DIR"
fi

echo "==> Clono GAGAvatar_track (FLAME + eyeball pose)"
if [[ ! -d "$TRACK_DIR" ]]; then
  sudo git clone https://github.com/xg-chu/GAGAvatar_track.git "$TRACK_DIR"
else
  echo "    già presente: $TRACK_DIR"
fi

echo "==> Segui i README upstream per pesi HuggingFace e renderer 3DGS custom."
echo "    Poi imposta in configs/avatar.yaml:"
echo "      avatar.backend: gagavatar"
echo "      gagavatar.repo_path: $GAGA_DIR"
echo "      gagavatar.checkpoint: $GAGA_DIR/assets/GAGAvatar.pt"
echo "      lipsync.backend: lipsync"
echo "Fatto."
