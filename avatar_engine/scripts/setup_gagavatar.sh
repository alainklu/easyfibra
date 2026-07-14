#!/usr/bin/env bash
# Clona GAGAvatar (NeurIPS 2024, https://github.com/xg-chu/GAGAvatar) e prepara
# l'ambiente per l'uso come backend di generazione avatar 3D one-shot.
#
# Uso:
#   scripts/setup_gagavatar.sh [directory_destinazione]
#
# Dopo l'esecuzione, configurare GenerationConfig(backend="gagavatar",
# gagavatar_repo_path=<directory_destinazione>, gagavatar_checkpoint=<path_ckpt>).
#
# Requisiti: GPU NVIDIA con CUDA per prestazioni real-time (vedi requirements-heavy.txt).

set -euo pipefail

DEST_DIR="${1:-./third_party/GAGAvatar}"
REPO_URL="https://github.com/xg-chu/GAGAvatar.git"

if [ -d "$DEST_DIR/.git" ]; then
    echo "Repo GAGAvatar gia' presente in $DEST_DIR, eseguo git pull..."
    git -C "$DEST_DIR" pull
else
    echo "Clonazione GAGAvatar in $DEST_DIR ..."
    git clone --depth 1 "$REPO_URL" "$DEST_DIR"
fi

echo "Installazione dipendenze Python (torch, ecc.)..."
pip install -r "$(dirname "$0")/../requirements-heavy.txt"
if [ -f "$DEST_DIR/requirements.txt" ]; then
    pip install -r "$DEST_DIR/requirements.txt"
fi

cat <<EOF

GAGAvatar clonato in: $DEST_DIR

Prossimi passi (manuali, richiedono accettazione licenza modello / download
da Google Drive secondo le istruzioni upstream):
  1. Scaricare i pesi pre-addestrati seguendo le istruzioni nel README del repo
     ($DEST_DIR/README.md).
  2. Annotare il percorso del checkpoint scaricato.
  3. Configurare avatar_engine:
       GenerationConfig(backend="gagavatar",
                         gagavatar_repo_path="$DEST_DIR",
                         gagavatar_checkpoint="<percorso_checkpoint>")
EOF
