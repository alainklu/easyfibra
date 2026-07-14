#!/usr/bin/env bash
# Clona SplattingAvatar (CVPR 2024, https://github.com/initialneil/SplattingAvatar)
# e prepara l'ambiente per l'uso come backend di generazione avatar 3D da video
# monoculare (full-body/head, >300 FPS su GPU desktop).
#
# Uso:
#   scripts/setup_splattingavatar.sh [directory_destinazione]
#
# Requisiti: GPU NVIDIA con CUDA + build tools (nvcc) per i moduli CUDA custom
# (gaussian rasterizer differenziabile embedded su mesh).

set -euo pipefail

DEST_DIR="${1:-./third_party/SplattingAvatar}"
REPO_URL="https://github.com/initialneil/SplattingAvatar.git"

if [ -d "$DEST_DIR/.git" ]; then
    echo "Repo SplattingAvatar gia' presente in $DEST_DIR, eseguo git pull..."
    git -C "$DEST_DIR" pull --recurse-submodules
else
    echo "Clonazione SplattingAvatar (con submodule) in $DEST_DIR ..."
    git clone --recurse-submodules --depth 1 "$REPO_URL" "$DEST_DIR"
fi

echo "Installazione dipendenze Python (torch, ecc.)..."
pip install -r "$(dirname "$0")/../requirements-heavy.txt"
if [ -f "$DEST_DIR/requirements.txt" ]; then
    pip install -r "$DEST_DIR/requirements.txt"
fi

cat <<EOF

SplattingAvatar clonato in: $DEST_DIR

Prossimi passi:
  1. Compilare gli eventuali moduli CUDA custom seguendo il README upstream
     ($DEST_DIR/README.md) - richiede nvcc installato e compatibile con la
     versione di torch usata.
  2. Registrare un breve video monoculare della persona (10-30s, volto/corpo
     ben illuminato, movimenti lenti) per l'addestramento dell'avatar.
  3. Configurare avatar_engine:
       backend = SplattingAvatarBackend(repo_path="$DEST_DIR", ...)
       asset = backend.train_from_video("video_cliente.mp4")
EOF
