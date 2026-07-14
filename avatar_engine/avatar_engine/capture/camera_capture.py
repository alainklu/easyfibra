"""Acquisizione dell'immagine del volto dalla telecamera per la generazione
dell'avatar 3D (fase di "enrollment" del cliente).

Il modulo espone:
- ``CameraCapture``: wrapper leggero su OpenCV ``VideoCapture`` per lo streaming
  continuo di frame (usato anche dal head-pose/eye tracking in tempo reale);
- ``capture_enrollment_photo``: acquisisce frame dalla telecamera finche' non
  rileva un volto sufficientemente grande e centrato, cosi' da garantire una
  buona foto sorgente per i backend di generazione avatar (GAGAvatar/SplattingAvatar
  richiedono un volto frontale ben illuminato per risultati di qualita').
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import resources

import numpy as np

from avatar_engine.config import CameraConfig


class CameraError(RuntimeError):
    """Errore di acquisizione dalla telecamera."""


def _haar_cascade_path() -> str:
    """Percorso del classificatore Haar per il volto, vendorizzato nel package.

    Non ci si appoggia al percorso ``cv2.data.haarcascades`` perche' alcune
    distribuzioni dei wheel ``opencv-python*`` non includono i file XML dei
    classificatori: vendorizzare il file (Apache-2.0, incluso nel repo OpenCV)
    rende il modulo autosufficiente e riproducibile.
    """

    return str(resources.files("avatar_engine.data") / "haarcascade_frontalface_default.xml")


@dataclass
class FaceCropQuality:
    ok: bool
    reason: str = ""
    face_bbox_px: tuple[int, int, int, int] | None = None  # x, y, w, h


class CameraCapture:
    """Wrapper su ``cv2.VideoCapture`` per lo streaming di frame BGR."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap = None

    def open(self) -> None:
        import cv2

        self._cap = cv2.VideoCapture(self.config.device_index)
        if not self._cap.isOpened():
            raise CameraError(f"impossibile aprire la telecamera (device_index={self.config.device_index})")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise CameraError("telecamera non aperta: chiamare open() prima di read()")
        ok, frame = self._cap.read()
        if not ok:
            raise CameraError("lettura frame dalla telecamera fallita")
        if self.config.mirror:
            frame = frame[:, ::-1, :]
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        return self.read()


def assess_face_crop(frame_bgr: np.ndarray, *, min_face_ratio: float = 0.15) -> FaceCropQuality:
    """Valuta se ``frame_bgr`` contiene un volto adeguato per generare l'avatar.

    Usa Haar cascade (incluso in OpenCV, nessun peso extra da scaricare) come
    detector leggero e veloce: e' sufficiente per un controllo di qualita'
    "il volto e' presente e abbastanza grande", non per un face-alignment fine
    (che e' delegato al backend di generazione scelto).
    """

    import cv2

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(_haar_cascade_path())
    if cascade.empty():
        raise CameraError(f"impossibile caricare il classificatore Haar da {_haar_cascade_path()}")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return FaceCropQuality(ok=False, reason="nessun volto rilevato")

    h, w = frame_bgr.shape[:2]
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    face_ratio = fw / w
    if face_ratio < min_face_ratio:
        return FaceCropQuality(ok=False, reason="volto troppo piccolo, avvicinarsi alla telecamera", face_bbox_px=(x, y, fw, fh))
    return FaceCropQuality(ok=True, face_bbox_px=(x, y, fw, fh))


def capture_enrollment_photo(
    capture: CameraCapture,
    *,
    timeout_s: float = 10.0,
    min_face_ratio: float = 0.15,
    stable_frames_required: int = 5,
) -> np.ndarray:
    """Acquisisce dalla telecamera un frame adeguato alla generazione dell'avatar.

    Attende che un volto sufficientemente grande sia rilevato in modo stabile
    per ``stable_frames_required`` frame consecutivi, per evitare di catturare
    la persona mentre sta ancora entrando nel campo visivo o si sta muovendo.
    """

    start = time.monotonic()
    stable_count = 0

    while time.monotonic() - start < timeout_s:
        frame = capture.read()
        quality = assess_face_crop(frame, min_face_ratio=min_face_ratio)
        if quality.ok:
            stable_count += 1
            if stable_count >= stable_frames_required:
                return frame
        else:
            stable_count = 0

    raise CameraError(
        f"nessuna foto valida acquisita entro {timeout_s}s "
        f"(ultimo motivo: volto non rilevato o troppo piccolo)"
    )
