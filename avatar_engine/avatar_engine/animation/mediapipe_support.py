"""Utility condivise per l'integrazione con MediaPipe Tasks (``FaceLandmarker``),
usate sia da :mod:`avatar_engine.animation.head_pose_tracker` che da
:mod:`avatar_engine.animation.eye_tracker`.

MediaPipe richiede un file modello ``.task`` scaricato separatamente (non
distribuito via pip, per restare leggeri): vedere
``scripts/download_mediapipe_models.sh``. Il percorso di default segue la
cache utente standard (``~/.cache/avatar_engine/mediapipe``), sovrascrivibile
con la variabile d'ambiente ``AVATAR_ENGINE_FACE_LANDMARKER_MODEL``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_FACE_LANDMARKER_MODEL_PATH = Path(
    os.environ.get(
        "AVATAR_ENGINE_FACE_LANDMARKER_MODEL",
        str(Path.home() / ".cache" / "avatar_engine" / "mediapipe" / "face_landmarker.task"),
    )
)


class MediaPipeModelNotFoundError(RuntimeError):
    pass


def create_face_landmarker(model_asset_path: str | Path | None, *, num_faces: int = 1):
    """Crea un'istanza ``FaceLandmarker`` (modalita' IMAGE) pronta all'uso.

    La modalita' IMAGE (frame-by-frame, stateless) e' scelta deliberatamente
    invece di VIDEO/LIVE_STREAM: lo smoothing temporale e' gia' applicato a
    valle da :class:`avatar_engine.animation.filters.OneEuroFilter`, quindi non
    serve lo stato interno di tracking di MediaPipe, e la modalita' IMAGE evita
    la gestione di timestamp monotoni crescenti richiesta da VIDEO.
    """

    try:
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - richiede dipendenza opzionale
        raise RuntimeError(
            "mediapipe non installato. Installare l'extra 'vision': pip install avatar-engine[vision]"
        ) from exc

    if model_asset_path is None:
        model_asset_path = DEFAULT_FACE_LANDMARKER_MODEL_PATH
    model_asset_path = Path(model_asset_path)
    if not model_asset_path.exists():
        raise MediaPipeModelNotFoundError(
            f"modello FaceLandmarker non trovato in {model_asset_path}. "
            f"Eseguire scripts/download_mediapipe_models.sh per scaricarlo."
        )

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_asset_path))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=num_faces,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def frame_to_mediapipe_image(frame_bgr: np.ndarray):
    """Converte un frame BGR (OpenCV) in un ``mp.Image`` RGB per FaceLandmarker."""

    import cv2
    import mediapipe as mp

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
