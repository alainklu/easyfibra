#!/usr/bin/env bash
# Demo locale headless: crea avatar mock da foto sintetica + lip-sync.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import wave, struct, math
from pathlib import Path
import cv2
import numpy as np

assets = Path("assets")
(assets / "avatars").mkdir(parents=True, exist_ok=True)
(assets / "audio").mkdir(parents=True, exist_ok=True)

# Foto sintetica
img = np.zeros((512, 512, 3), dtype=np.uint8)
img[:] = (40, 60, 90)
cv2.circle(img, (256, 240), 140, (200, 180, 160), -1)
cv2.imwrite(str(assets / "demo_face.jpg"), img)

# WAV 1s tono
path = assets / "audio" / "demo_tts.wav"
with wave.open(str(path), "w") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    for i in range(16000):
        val = int(12000 * math.sin(2 * math.pi * 220 * i / 16000))
        wf.writeframes(struct.pack("<h", val))
print("assets pronti")
PY

python3 -m modules.avatar --config configs/avatar.yaml --no-display &
PID=$!
sleep 1
python3 -m orchestrator.main --photo assets/demo_face.jpg --identity demo --audio assets/audio/demo_tts.wav || true
kill "$PID" 2>/dev/null || true
echo "Demo completata."
