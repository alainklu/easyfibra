#!/usr/bin/env bash
# Setup dipendenze open-source per modulo avatar umanoide
# Target: Ubuntu x86_64 con GPU NVIDIA (CUDA 11.8+)

set -euo pipefail

GAGAVATAR_DIR="${GAGAVATAR_DIR:-$HOME/GAGAvatar}"
SPLATTING_DIR="${SPLATTING_DIR:-$HOME/SplattingAvatar}"
PYTHON="${PYTHON:-python3}"

echo "=== Setup Modulo Avatar Umanoide (100% Open Source) ==="

# 0. Dipendenze di sistema Ubuntu (monitor 40", rendering OpenGL/EGL)
if command -v apt-get &>/dev/null; then
    echo "[0/6] Dipendenze di sistema Ubuntu..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq \
        libegl1 libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        v4l-utils 2>/dev/null || true
fi

# 1. Dipendenze Python base
echo "[1/6] Installazione pacchetto humanoid-avatar..."
pip install -e ".[dev]"

# 2. Dipendenze opzionali TTS e lip-sync
echo "[2/6] Installazione TTS e Wav2Lip..."
pip install -e ".[tts,lip-sync]" 2>/dev/null || echo "  (alcune dipendenze opzionali non disponibili)"

# 3. GAGAvatar (NeurIPS 2024) — avatar 3D Gaussian one-shot
if [ ! -d "$GAGAVATAR_DIR" ]; then
    echo "[3/6] Clone GAGAvatar..."
    git clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git "$GAGAVATAR_DIR"
else
    echo "[3/6] GAGAvatar già presente in $GAGAVATAR_DIR"
fi

if [ -d "$GAGAVATAR_DIR" ]; then
    echo "  Installazione diff-gaussian-rasterization (CUDA)..."
    if [ ! -d "$GAGAVATAR_DIR/diff-gaussian-rasterization" ]; then
        git clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git \
            "$GAGAVATAR_DIR/diff-gaussian-rasterization"
    fi
    pip install "$GAGAVATAR_DIR/diff-gaussian-rasterization" 2>/dev/null || \
        echo "  ATTENZIONE: diff-gaussian-rasterization richiede CUDA. Installare manualmente."

    pip install lightning pytorch3d 2>/dev/null || true

    if [ ! -f "$GAGAVATAR_DIR/assets/GAGAvatar.pt" ]; then
        echo "  Scaricare il modello pre-addestrato:"
        echo "    https://github.com/xg-chu/GAGAvatar#pre-trained-model"
        echo "    → $GAGAVATAR_DIR/assets/GAGAvatar.pt"
    fi
fi

# 4. SplattingAvatar (CVPR 2024) — alternativa full-body
if [ ! -d "$SPLATTING_DIR" ]; then
    echo "[4/6] Clone SplattingAvatar (opzionale)..."
    git clone https://github.com/TingtingLiao/SplattingAvatar.git "$SPLATTING_DIR" 2>/dev/null || \
        echo "  SplattingAvatar non clonato (opzionale)"
else
    echo "[4/6] SplattingAvatar già presente"
fi

# 5. Modello MediaPipe Face Landmarker
MODEL_CACHE="$PWD/data/cache/face_landmarker.task"
if [ ! -f "$MODEL_CACHE" ]; then
    echo "[5/6] Download modello MediaPipe Face Landmarker..."
    mkdir -p "$(dirname "$MODEL_CACHE")"
    curl -fsSL -o "$MODEL_CACHE" \
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
else
    echo "[5/6] Modello Face Landmarker già presente"
fi

# 6. Verifica sistema
echo "[6/6] Verifica installazione..."
$PYTHON -c "
import cv2, mediapipe, zmq, numpy
print(f'  OpenCV {cv2.__version__}')
print(f'  MediaPipe {mediapipe.__version__}')
print(f'  PyZMQ {zmq.zmq_version()}')
print(f'  NumPy {numpy.__version__}')
try:
    import torch
    print(f'  PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})')
except ImportError:
    print('  PyTorch non installato (richiesto per GAGAvatar GPU)')
"

echo ""
echo "=== Setup completato ==="
echo "Avvio sistema:"
echo "  humanoid-orchestrator                    # Avvia tutti i moduli"
echo "  humanoid-avatar --create-from foto.jpg   # Solo modulo avatar"
echo ""
echo "Configurazione: config/system.yaml"
