"""Tracking facciale real-time con MediaPipe Face Landmarker (Tasks API v0.10+)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from modules.avatar.mediapipe_utils import create_face_landmarker, frame_to_mp_image
from orchestrator.config import FaceTrackingConfig

logger = logging.getLogger(__name__)


@dataclass
class FaceTrackingResult:
    """Risultato tracking facciale per un frame."""

    detected: bool = False
    landmarks: np.ndarray | None = None  # (N, 3) normalizzati
    landmarks_2d: np.ndarray | None = None  # (N, 2) pixel
    blendshapes: dict[str, float] = field(default_factory=dict)
    head_pose: dict[str, float] = field(default_factory=dict)
    bounding_box: tuple[int, int, int, int] | None = None
    confidence: float = 0.0


_NOSE_TIP = 1
_CHIN = 152
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263
_LEFT_MOUTH = 61
_RIGHT_MOUTH = 291


class FaceTracker:
    """Tracker facciale per driving espressioni avatar in tempo reale."""

    def __init__(self, config: FaceTrackingConfig | None = None):
        config = config or FaceTrackingConfig()
        self._landmarker = create_face_landmarker(
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_blendshapes=True,
        )
        self._frame_idx = 0

    def process(self, frame: np.ndarray) -> FaceTrackingResult:
        result = FaceTrackingResult()
        h, w = frame.shape[:2]
        mp_image = frame_to_mp_image(frame)
        mp_result = self._landmarker.detect(mp_image)

        if not mp_result.face_landmarks:
            return result

        face_landmarks = mp_result.face_landmarks[0]
        landmarks_3d = np.array(
            [[lm.x, lm.y, lm.z] for lm in face_landmarks], dtype=np.float32
        )
        landmarks_2d = np.array(
            [[lm.x * w, lm.y * h] for lm in face_landmarks], dtype=np.float32
        )

        result.detected = True
        result.landmarks = landmarks_3d
        result.landmarks_2d = landmarks_2d
        result.confidence = 1.0
        result.head_pose = self._estimate_head_pose(landmarks_3d, w, h)
        result.bounding_box = self._compute_bbox(landmarks_2d)

        if mp_result.face_blendshapes:
            result.blendshapes = {
                cat.category_name: cat.score
                for cat in mp_result.face_blendshapes[0]
            }
        else:
            result.blendshapes = self._estimate_blendshapes(landmarks_3d)

        return result

    def _estimate_head_pose(self, landmarks: np.ndarray, w: int, h: int) -> dict[str, float]:
        image_points = np.array(
            [
                (landmarks[_NOSE_TIP][0] * w, landmarks[_NOSE_TIP][1] * h),
                (landmarks[_CHIN][0] * w, landmarks[_CHIN][1] * h),
                (landmarks[_LEFT_EYE_OUTER][0] * w, landmarks[_LEFT_EYE_OUTER][1] * h),
                (landmarks[_RIGHT_EYE_OUTER][0] * w, landmarks[_RIGHT_EYE_OUTER][1] * h),
                (landmarks[_LEFT_MOUTH][0] * w, landmarks[_LEFT_MOUTH][1] * h),
                (landmarks[_RIGHT_MOUTH][0] * w, landmarks[_RIGHT_MOUTH][1] * h),
            ],
            dtype=np.float64,
        )
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, -63.6, -12.5),
                (-43.3, 32.7, -26.0),
                (43.3, 32.7, -26.0),
                (-28.9, -28.9, -24.1),
                (28.9, -28.9, -24.1),
            ],
            dtype=np.float64,
        )
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        success, rotation_vec, _ = cv2.solvePnP(
            model_points, image_points, camera_matrix, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)
        return {"pitch": float(angles[0]), "yaw": float(angles[1]), "roll": float(angles[2])}

    def _estimate_blendshapes(self, landmarks: np.ndarray) -> dict[str, float]:
        def dist(a: int, b: int) -> float:
            return float(np.linalg.norm(landmarks[a] - landmarks[b]))

        mouth_open = dist(13, 14) / max(dist(61, 291), 1e-6)
        smile = dist(61, 291) / max(dist(33, 263), 1e-6)
        brow_raise = landmarks[10][1] - landmarks[_NOSE_TIP][1]
        return {
            "jawOpen": min(1.0, mouth_open * 3.0),
            "mouthSmile": min(1.0, max(0.0, (smile - 0.8) * 5.0)),
            "browInnerUp": min(1.0, max(0.0, -brow_raise * 10.0)),
        }

    def _compute_bbox(self, landmarks_2d: np.ndarray) -> tuple[int, int, int, int]:
        x_min, y_min = landmarks_2d.min(axis=0)
        x_max, y_max = landmarks_2d.max(axis=0)
        return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)

    def close(self) -> None:
        self._landmarker.close()
