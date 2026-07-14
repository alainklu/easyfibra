"""Tracking della persona davanti alla telecamera (MediaPipe, open-source).

Fornisce all'animatore:
- posizione del volto nel frame -> l'avatar "segue" l'utente con testa e sguardo
- blendshape ARKit dell'utente -> mirroring opzionale delle espressioni
- presenza/assenza della persona -> eventi verso l'orchestratore

MediaPipe Face Landmarker è Apache-2.0 e gira in CPU in tempo reale, quindi non
sottrae GPU al rendering Gaussian Splatting.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TrackingResult:
    """Risultato di un ciclo di tracking."""

    face_present: bool = False
    # Centro del volto nel frame, normalizzato in [-1, 1] (0,0 = centro).
    face_x: float = 0.0
    face_y: float = 0.0
    # Dimensione relativa del volto (proxy della distanza dalla camera).
    face_size: float = 0.0
    # Blendshape ARKit dell'utente (per mirroring espressioni).
    blendshapes: dict[str, float] = field(default_factory=dict)
    timestamp: float = 0.0


class FaceTracker:
    """Legge la webcam e stima posizione/espressioni del volto in un thread."""

    def __init__(self, camera_index: int = 0, fps: int = 30):
        self._camera_index = camera_index
        self._interval = 1.0 / max(1, fps)
        self._lock = threading.Lock()
        self._latest = TrackingResult()
        self._running = False
        self._thread: threading.Thread | None = None
        self._capture = None
        self._landmarker = None

    # -- API pubblica ------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._open_camera()
        self._open_landmarker()
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="face-tracker", daemon=True
        )
        self._thread.start()
        logger.info("Face tracker avviato (camera %d)", self._camera_index)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def latest(self) -> TrackingResult:
        with self._lock:
            return self._latest

    # -- Implementazione ----------------------------------------------------

    def _open_camera(self) -> None:
        import cv2

        self._capture = cv2.VideoCapture(self._camera_index)
        if not self._capture.isOpened():
            raise RuntimeError(
                f"Impossibile aprire la telecamera {self._camera_index}"
            )

    def _open_landmarker(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = _find_face_landmarker_model()
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                output_face_blendshapes=True,
                num_faces=1,
                running_mode=vision.RunningMode.VIDEO,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
        except Exception as exc:  # mediapipe assente o modello mancante
            logger.warning(
                "MediaPipe non disponibile (%s): tracking limitato a "
                "rilevamento volto OpenCV", exc,
            )
            self._landmarker = None

    def _loop(self) -> None:
        detector = None
        if self._landmarker is None:
            from avatar_module.vision import FaceDetector

            detector = FaceDetector()
        while self._running:
            started = time.monotonic()
            ok, frame = self._capture.read()
            if not ok:
                time.sleep(0.1)
                continue
            if self._landmarker is not None:
                result = self._process_mediapipe(frame)
            else:
                result = self._process_fallback(frame, detector)
            result.timestamp = time.monotonic()
            with self._lock:
                self._latest = result
            elapsed = time.monotonic() - started
            if elapsed < self._interval:
                time.sleep(self._interval - elapsed)

    def _process_mediapipe(self, frame) -> TrackingResult:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        detection = self._landmarker.detect_for_video(
            mp_image, int(time.monotonic() * 1000)
        )
        if not detection.face_landmarks:
            return TrackingResult(face_present=False)

        landmarks = detection.face_landmarks[0]
        xs = [p.x for p in landmarks]
        ys = [p.y for p in landmarks]
        center_x = (min(xs) + max(xs)) / 2.0
        center_y = (min(ys) + max(ys)) / 2.0
        size = max(xs) - min(xs)

        blendshapes: dict[str, float] = {}
        if detection.face_blendshapes:
            for category in detection.face_blendshapes[0]:
                blendshapes[category.category_name] = float(category.score)

        return TrackingResult(
            face_present=True,
            face_x=center_x * 2.0 - 1.0,
            face_y=1.0 - center_y * 2.0,
            face_size=size,
            blendshapes=blendshapes,
        )

    def _process_fallback(self, frame, detector) -> TrackingResult:
        face = detector.detect(frame) if detector.available else None
        if face is None:
            return TrackingResult(face_present=False)
        x, y, w, h = face
        frame_h, frame_w = frame.shape[:2]
        center_x = (x + w / 2.0) / frame_w
        center_y = (y + h / 2.0) / frame_h
        return TrackingResult(
            face_present=True,
            face_x=center_x * 2.0 - 1.0,
            face_y=1.0 - center_y * 2.0,
            face_size=w / frame_w,
        )


def _find_face_landmarker_model() -> str:
    """Cerca il modello face_landmarker.task nei percorsi noti."""
    from pathlib import Path

    candidates = [
        Path("models/mediapipe/face_landmarker.task"),
        Path.home() / ".cache/avatar_module/face_landmarker.task",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        "Modello face_landmarker.task non trovato. Scaricalo con: "
        "scripts/download_models.sh"
    )
