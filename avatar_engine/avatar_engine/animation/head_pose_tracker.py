"""Head-pose tracking: stima l'orientamento della testa della persona davanti alla
telecamera (per far "seguire" la persona dall'avatar) e la stabilizza con un filtro
One-Euro prima di inviarla al renderer.

La stima vera e propria (``HeadPoseEstimator``) si appoggia alla MediaPipe Tasks
API (``FaceLandmarker``, l'API vision corrente di MediaPipe) ed e' quindi una
dipendenza "vision" opzionale (``pip install avatar-engine[vision]``), che
richiede anche il modello ``face_landmarker.task`` (vedi
``scripts/download_mediapipe_models.sh``). La logica di filtraggio/limitazione
(``FollowController``) e' invece pura logica Python testabile senza telecamera
né MediaPipe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avatar_engine.animation.filters import OneEuroFilter, clamp
from avatar_engine.animation.mediapipe_support import (
    DEFAULT_FACE_LANDMARKER_MODEL_PATH,
    create_face_landmarker,
    frame_to_mediapipe_image,
)
from avatar_engine.config import AnimationConfig

# Indici dei landmark (topologia a 478 punti, condivisa da Face Mesh e FaceLandmarker)
# usati per la stima della posa.
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263
_NOSE_TIP = 1
_CHIN = 152
_FOREHEAD = 10


@dataclass
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


class HeadPoseEstimator:
    """Stima la posa della testa da un frame BGR usando MediaPipe FaceLandmarker.

    Approccio geometrico leggero (angoli approssimati dai landmark chiave) pensato
    per il "following" in tempo reale: non e' una stima metrica accurata, ma e'
    sufficiente e molto piu' economica di un solver PnP completo per guidare
    l'animazione dell'avatar a 30-60 Hz su CPU.
    """

    def __init__(self, model_asset_path: str | Path | None = DEFAULT_FACE_LANDMARKER_MODEL_PATH) -> None:
        self._landmarker = create_face_landmarker(model_asset_path)

    def estimate(self, frame_bgr: np.ndarray) -> HeadPose | None:
        """Ritorna la posa stimata, oppure ``None`` se nessun volto e' rilevato."""

        mp_image = frame_to_mediapipe_image(frame_bgr)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        landmarks = result.face_landmarks[0]
        pts = {
            "left_eye": np.array([landmarks[_LEFT_EYE_OUTER].x * w, landmarks[_LEFT_EYE_OUTER].y * h]),
            "right_eye": np.array([landmarks[_RIGHT_EYE_OUTER].x * w, landmarks[_RIGHT_EYE_OUTER].y * h]),
            "nose": np.array([landmarks[_NOSE_TIP].x * w, landmarks[_NOSE_TIP].y * h]),
            "chin": np.array([landmarks[_CHIN].x * w, landmarks[_CHIN].y * h]),
            "forehead": np.array([landmarks[_FOREHEAD].x * w, landmarks[_FOREHEAD].y * h]),
        }
        return estimate_head_pose_from_landmarks(pts, frame_width=w)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HeadPoseEstimator":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def estimate_head_pose_from_landmarks(pts: dict[str, np.ndarray], *, frame_width: float) -> HeadPose:
    """Calcola yaw/pitch/roll approssimati da 5 landmark 2D del volto.

    Funzione pura (nessuna dipendenza da MediaPipe/OpenCV) cosi' da poter essere
    testata con coordinate sintetiche.
    """

    eye_vec = pts["right_eye"] - pts["left_eye"]
    roll_deg = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))

    eye_center = (pts["left_eye"] + pts["right_eye"]) / 2.0
    face_horizontal_span = max(abs(eye_vec[0]), 1e-6)
    nose_offset_x = pts["nose"][0] - eye_center[0]
    yaw_deg = clamp((nose_offset_x / face_horizontal_span) * 90.0, -90.0, 90.0)

    vertical_span = max(abs(pts["chin"][1] - pts["forehead"][1]), 1e-6)
    face_vertical_center = (pts["chin"][1] + pts["forehead"][1]) / 2.0
    nose_offset_y = pts["nose"][1] - face_vertical_center
    pitch_deg = clamp((nose_offset_y / vertical_span) * 90.0, -90.0, 90.0)

    return HeadPose(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)


class FollowController:
    """Applica smoothing (One-Euro) e limiti di escursione alla posa della testa,
    cosi' che l'avatar "segua" la persona con movimenti fluidi e naturali.

    Se il tracking e' disabilitato o non viene rilevato alcun volto, la posa
    ritorna dolcemente alla posizione neutra (0, 0, 0) invece di scattare.
    """

    def __init__(self, config: AnimationConfig | None = None) -> None:
        self.config = config or AnimationConfig()
        self._yaw = OneEuroFilter(
            self.config.smoothing_min_cutoff, self.config.smoothing_beta, self.config.smoothing_d_cutoff
        )
        self._pitch = OneEuroFilter(
            self.config.smoothing_min_cutoff, self.config.smoothing_beta, self.config.smoothing_d_cutoff
        )
        self._roll = OneEuroFilter(
            self.config.smoothing_min_cutoff, self.config.smoothing_beta, self.config.smoothing_d_cutoff
        )

    def update(self, target: HeadPose | None, timestamp: float) -> HeadPose:
        if not self.config.follow_enabled or target is None:
            target = HeadPose(0.0, 0.0, 0.0)

        yaw = clamp(self._yaw.filter(target.yaw_deg, timestamp), -self.config.max_yaw_deg, self.config.max_yaw_deg)
        pitch = clamp(
            self._pitch.filter(target.pitch_deg, timestamp), -self.config.max_pitch_deg, self.config.max_pitch_deg
        )
        roll = clamp(
            self._roll.filter(target.roll_deg, timestamp), -self.config.max_roll_deg, self.config.max_roll_deg
        )
        return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)

    def reset(self) -> None:
        self._yaw.reset()
        self._pitch.reset()
        self._roll.reset()
