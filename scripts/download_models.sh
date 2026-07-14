#!/usr/bin/env bash
# Scarica repository e modelli open-source usati dal modulo avatar.
# Tutti i componenti sono open-source; i checkpoint GAGAvatar e FLAME
# richiedono l'accettazione delle rispettive licenze (vedi note sotto).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p third_party models/gagavatar models/wav2lip models/mediapipe models/opencv

echo "==> YuNet face detector per OpenCV (Apache-2.0, opencv_zoo)"
if [ ! -f models/opencv/face_detection_yunet.onnx ]; then
  wget -q --show-progress -O models/opencv/face_detection_yunet.onnx \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
fi

echo "==> MediaPipe Face Landmarker (Apache-2.0)"
if [ ! -f models/mediapipe/face_landmarker.task ]; then
  wget -q --show-progress -O models/mediapipe/face_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
fi

echo "==> GAGAvatar (NeurIPS 2024, https://github.com/xg-chu/GAGAvatar)"
if [ ! -d third_party/GAGAvatar ]; then
  git clone --depth 1 https://github.com/xg-chu/GAGAvatar third_party/GAGAvatar
fi
cat <<'EOF'
    NOTA GAGAvatar:
    - I checkpoint si scaricano con lo script del repo:
        cd third_party/GAGAvatar && bash ./build_resources.sh
    - GAGAvatar dipende da FLAME (https://flame.is.tue.mpg.de/): registrarsi
      e accettare la licenza per scaricare il modello FLAME 2020.
    - Copiare/linkare il checkpoint principale in models/gagavatar/GAGAvatar.pt
EOF

echo "==> Wav2Lip (per lip-sync offline di alta qualita, opzionale)"
if [ ! -d third_party/Wav2Lip ]; then
  git clone --depth 1 https://github.com/Rudrabha/Wav2Lip third_party/Wav2Lip
fi
cat <<'EOF'
    NOTA Wav2Lip:
    - Checkpoint wav2lip_gan.pth: link nel README del repo
      (https://github.com/Rudrabha/Wav2Lip#getting-the-weights)
    - Salvarlo in models/wav2lip/wav2lip_gan.pth
EOF

echo "Fatto. Vedi le note sopra per i checkpoint con licenza da accettare."
