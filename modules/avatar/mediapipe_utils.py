"""Utility MediaPipe Tasks API (v0.10+) con download automatico modello."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "face_landmarker.task"


def get_face_landmarker_model() -> str:
    """Scarica e restituisce path al modello Face Landmarker."""
    if MODEL_CACHE.exists():
        return str(MODEL_CACHE)

    MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Download modello Face Landmarker...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_CACHE)
    except Exception as exc:
        raise RuntimeError(
            f"Impossibile scaricare face_landmarker.task: {exc}. "
            f"Scaricare manualmente da {MODEL_URL}"
        ) from exc
    return str(MODEL_CACHE)


def create_face_landmarker(
    running_mode: vision.RunningMode = vision.RunningMode.IMAGE,
    num_faces: int = 1,
    min_detection_confidence: float = 0.7,
    min_tracking_confidence: float = 0.5,
    output_blendshapes: bool = True,
) -> vision.FaceLandmarker:
    """Crea FaceLandmarker con MediaPipe Tasks API."""
    model_path = get_face_landmarker_model()
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=running_mode,
        num_faces=num_faces,
        min_face_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_face_blendshapes=output_blendshapes,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def frame_to_mp_image(frame_bgr) -> mp.Image:
    """Converte frame OpenCV BGR in mp.Image RGB."""
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
