#!/usr/bin/env bash
# Clona Wav2Lip (https://github.com/Rudrabha/Wav2Lip) per il lipsync offline
# ad alta qualita' (contenuti pre-registrati, non dialogo interattivo realtime:
# per quello avatar_engine usa il backend viseme_realtime, vedi README).
#
# Uso:
#   scripts/setup_wav2lip.sh [directory_destinazione]
#
# In alternativa al clone del repo, e' possibile installare il pacchetto pip
# 'lipsync' (wrapper Wav2Lip): in tal caso questo script non e' necessario,
# avatar_engine.lipsync.wav2lip_backend.Wav2LipBackend lo rileva automaticamente.

set -euo pipefail

DEST_DIR="${1:-./third_party/Wav2Lip}"
REPO_URL="https://github.com/Rudrabha/Wav2Lip.git"

if [ -d "$DEST_DIR/.git" ]; then
    echo "Repo Wav2Lip gia' presente in $DEST_DIR, eseguo git pull..."
    git -C "$DEST_DIR" pull
else
    echo "Clonazione Wav2Lip in $DEST_DIR ..."
    git clone --depth 1 "$REPO_URL" "$DEST_DIR"
fi

mkdir -p "$DEST_DIR/checkpoints"

echo "Installazione dipendenze Python (torch, librosa, ecc.)..."
pip install -r "$(dirname "$0")/../requirements-heavy.txt"
if [ -f "$DEST_DIR/requirements.txt" ]; then
    pip install -r "$DEST_DIR/requirements.txt"
fi

cat <<EOF

Wav2Lip clonato in: $DEST_DIR

Prossimi passi:
  1. Scaricare i checkpoint pre-addestrati (wav2lip.pth / wav2lip_gan.pth)
     seguendo le istruzioni nel README del repo e posizionarli in
     $DEST_DIR/checkpoints/.
  2. (Opzionale) Per l'upscaling GFPGAN citato nel brief, installare
     https://github.com/TencentARC/GFPGAN come post-processing separato
     sui frame generati da Wav2Lip.
  3. Configurare avatar_engine:
       Wav2LipBackend(repo_path="$DEST_DIR", config=LipsyncConfig(
           wav2lip_checkpoint="$DEST_DIR/checkpoints/wav2lip_gan.pth"))
EOF
