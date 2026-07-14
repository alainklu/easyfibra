"""Tracking oculare con MediaPipe iris landmarks (Tasks API v0.10+)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from mediapipe.tasks.python import vision

from modules.avatar.mediapipe_utils import create_face_landmarker, frame_to_mp_image
from orchestrator.config import EyeTrackingConfig

logger = logging.getLogger(__name__)

_LEFT_EYE_CENTER = 468
_RIGHT_EYE_CENTER = 473


@dataclass
class GazeResult:
    detected: bool = False
    left_iris: np.ndarray | None = None
    right_iris: np.ndarray | None = None
    gaze_direction: np.ndarray | None = None
    confidence: float = 0.0


class EyeTracker:
    """Tracker oculare per sincronizzare lo sguardo dell'avatar con l'utente."""

    def __init__(self, config: EyeTrackingConfig | None = None):
        config = config or EyeTrackingConfig()
        self._smoothing = config.gaze_smoothing
        self._prev_gaze: np.ndarray | None = None
        self._landmarker = create_face_landmarker(
            running_mode=vision.RunningMode.IMAGE,
            output_blendshapes=False,
        )

    def process(self, frame: np.ndarray) -> GazeResult:
        result = GazeResult()
        mp_image = frame_to_mp_image(frame)
        mp_result = self._landmarker.detect(mp_image)

        if not mp_result.face_landmarks:
            return result

        landmarks = mp_result.face_landmarks[0]
        if len(landmarks) < 478:
            return result

        left_iris = np.array([landmarks[_LEFT_EYE_CENTER].x, landmarks[_LEFT_EYE_CENTER].y, landmarks[_LEFT_EYE_CENTER].z])
        right_iris = np.array([landmarks[_RIGHT_EYE_CENTER].x, landmarks[_RIGHT_EYE_CENTER].y, landmarks[_RIGHT_EYE_CENTER].z])

        nose = np.array([landmarks[1].x, landmarks[1].y, landmarks[1].z])
        gaze = (left_iris + right_iris) / 2.0 - nose
        norm = np.linalg.norm(gaze)
        if norm > 1e-6:
            gaze = gaze / norm

        if self._prev_gaze is not None and self._smoothing > 0:
            alpha = 1.0 - self._smoothing
            gaze = alpha * gaze + self._smoothing * self._prev_gaze
            gaze = gaze / max(np.linalg.norm(gaze), 1e-6)

        self._prev_gaze = gaze.copy()
        result.detected = True
        result.left_iris = left_iris
        result.right_iris = right_iris
        result.gaze_direction = gaze
        result.confidence = 1.0
        return result

    def close(self) -> None:
        self._landmarker.close()
