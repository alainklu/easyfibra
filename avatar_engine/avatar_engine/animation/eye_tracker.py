"""Eye tracking / gaze estimation: fa in modo che l'avatar guardi la persona
rilevata dalla telecamera (o un punto di interesse indicato dall'orchestratore,
ad es. la posizione della persona riconosciuta dal modulo biometrico).

Come per il head-pose tracking, la stima vera e propria (MediaPipe iris
landmarks) e' separata dalla logica di filtraggio/limitazione, che e' pura
e testabile senza telecamera.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avatar_engine.animation.filters import OneEuroFilter2D, clamp
from avatar_engine.animation.mediapipe_support import (
    DEFAULT_FACE_LANDMARKER_MODEL_PATH,
    create_face_landmarker,
    frame_to_mediapipe_image,
)
from avatar_engine.config import AnimationConfig

# Indici dei landmark iride sinistra/destra (topologia a 478 punti restituita
# da FaceLandmarker, coerente con la vecchia Face Mesh con refine_landmarks=True).
_LEFT_IRIS = [468, 469, 470, 471]
_RIGHT_IRIS = [473, 474, 475, 476]
_LEFT_EYE_CORNERS = (33, 133)
_RIGHT_EYE_CORNERS = (362, 263)


@dataclass
class GazeTarget:
    """Direzione dello sguardo normalizzata in [-1, 1] (0 = centro)."""

    x: float
    y: float


class GazeEstimator:
    """Stima la direzione dello sguardo dai landmark dell'iride (MediaPipe FaceLandmarker)."""

    def __init__(self, model_asset_path: str | Path | None = DEFAULT_FACE_LANDMARKER_MODEL_PATH) -> None:
        self._landmarker = create_face_landmarker(model_asset_path)

    def estimate(self, frame_bgr: np.ndarray) -> GazeTarget | None:
        mp_image = frame_to_mediapipe_image(frame_bgr)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        landmarks = result.face_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
        return estimate_gaze_from_landmarks(pts)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "GazeEstimator":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _eye_gaze_ratio(points: np.ndarray, iris_idx: list[int], corners: tuple[int, int]) -> tuple[float, float]:
    iris_center = points[iris_idx].mean(axis=0)
    left_corner, right_corner = points[corners[0]], points[corners[1]]
    eye_center = (left_corner + right_corner) / 2.0
    eye_width = max(np.linalg.norm(right_corner - left_corner), 1e-6)
    eye_height = eye_width * 0.5  # approssimazione: apertura occhio ~ meta' della larghezza
    dx = (iris_center[0] - eye_center[0]) / (eye_width / 2.0)
    dy = (iris_center[1] - eye_center[1]) / (eye_height / 2.0)
    return dx, dy


def estimate_gaze_from_landmarks(points: np.ndarray) -> GazeTarget:
    """Calcola lo sguardo normalizzato da landmark 2D del volto (funzione pura)."""

    left_dx, left_dy = _eye_gaze_ratio(points, _LEFT_IRIS, _LEFT_EYE_CORNERS)
    right_dx, right_dy = _eye_gaze_ratio(points, _RIGHT_IRIS, _RIGHT_EYE_CORNERS)
    x = clamp((left_dx + right_dx) / 2.0, -1.0, 1.0)
    y = clamp((left_dy + right_dy) / 2.0, -1.0, 1.0)
    return GazeTarget(x=x, y=y)


class GazeController:
    """Applica smoothing e limiti alla direzione dello sguardo dell'avatar.

    Supporta due modalita':
    - tracking dal volto rilevato dalla telecamera (``update``);
    - puntamento verso una posizione esplicita nel campo visivo, ad es. la
      posizione della persona riconosciuta dal modulo biometrico
      (``update_towards_point``), utile quando la persona non e' ben
      inquadrata dalla telecamera dell'avatar ma la sua posizione e' nota
      da un altro sensore del sistema (es. una camera wide-angle).
    """

    def __init__(self, config: AnimationConfig | None = None) -> None:
        self.config = config or AnimationConfig()
        self._filter = OneEuroFilter2D(
            self.config.smoothing_min_cutoff, self.config.smoothing_beta, self.config.smoothing_d_cutoff
        )

    def update(self, target: GazeTarget | None, timestamp: float) -> GazeTarget:
        if not self.config.gaze_tracking_enabled or target is None:
            target = GazeTarget(0.0, 0.0)
        x, y = self._filter.filter(target.x, target.y, timestamp)
        return GazeTarget(x=clamp(x, -1.0, 1.0), y=clamp(y, -1.0, 1.0))

    def update_towards_point(
        self, point_normalized: tuple[float, float], timestamp: float
    ) -> GazeTarget:
        """Calcola lo sguardo puntato verso ``point_normalized`` (x, y in [-1, 1])."""

        x, y = point_normalized
        return self.update(GazeTarget(x=x, y=y), timestamp)

    def reset(self) -> None:
        self._filter.reset()
