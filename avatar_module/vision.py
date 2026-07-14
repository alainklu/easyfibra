"""Rilevamento volto condiviso (generatore e tracker di fallback).

Backend, in ordine di preferenza:
1. FaceDetectorYN (YuNet, OpenCV >= 4.5.4 e 5.x) se il modello ONNX e presente
   (models/opencv/face_detection_yunet.onnx, Apache-2.0, ~230 KB da opencv_zoo)
2. CascadeClassifier Haar (solo OpenCV 4.x: rimosso in OpenCV 5)

Se nessun backend e disponibile ritorna sempre None (i chiamanti degradano:
ritaglio centrale in generazione, nessun tracking di fallback).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_YUNET_PATHS = (
    Path("models/opencv/face_detection_yunet.onnx"),
    Path.home() / ".cache/avatar_module/face_detection_yunet.onnx",
)


class FaceDetector:
    """Rileva il volto piu grande in un frame BGR. Ritorna (x, y, w, h) o None."""

    def __init__(self):
        import cv2

        self._backend = None
        self._yunet = None
        self._haar = None
        self._yunet_size: tuple[int, int] | None = None

        model = next((p for p in _YUNET_PATHS if p.exists()), None)
        if model is not None and hasattr(cv2, "FaceDetectorYN_create"):
            self._yunet = cv2.FaceDetectorYN_create(
                str(model), "", (320, 320), score_threshold=0.7
            )
            self._backend = "yunet"
        elif hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade.exists():
                self._haar = cv2.CascadeClassifier(str(cascade))
                self._backend = "haar"
        if self._backend is None:
            logger.warning(
                "Nessun rilevatore volto OpenCV disponibile: scaricare YuNet con "
                "scripts/download_models.sh (models/opencv/face_detection_yunet.onnx)"
            )

    @property
    def available(self) -> bool:
        return self._backend is not None

    def detect(self, frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        if self._backend == "yunet":
            return self._detect_yunet(frame_bgr)
        if self._backend == "haar":
            return self._detect_haar(frame_bgr)
        return None

    def _detect_yunet(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        if self._yunet_size != (w, h):
            self._yunet.setInputSize((w, h))
            self._yunet_size = (w, h)
        _, faces = self._yunet.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = (int(v) for v in best[:4])
        return max(0, x), max(0, y), fw, fh

    def _detect_haar(self, frame_bgr: np.ndarray):
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return int(x), int(y), int(w), int(h)
