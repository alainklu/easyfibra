#!/usr/bin/env bash
# Scarica il modello MediaPipe FaceLandmarker (Tasks API) usato da
# avatar_engine.animation.head_pose_tracker e avatar_engine.animation.eye_tracker
# per il head-pose tracking e l'eye tracking real-time.
#
# Uso:
#   scripts/download_mediapipe_models.sh [directory_destinazione]
#
# Default: ~/.cache/avatar_engine/mediapipe/face_landmarker.task
# (stesso percorso di default letto da AVATAR_ENGINE_FACE_LANDMARKER_MODEL).

set -euo pipefail

DEST_DIR="${1:-$HOME/.cache/avatar_engine/mediapipe}"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DEST_FILE="$DEST_DIR/face_landmarker.task"

mkdir -p "$DEST_DIR"
echo "Scaricamento modello FaceLandmarker in $DEST_FILE ..."
curl -fL --progress-bar -o "$DEST_FILE" "$MODEL_URL"
echo "Fatto. Imposta AVATAR_ENGINE_FACE_LANDMARKER_MODEL=$DEST_FILE se usi una directory non standard."
