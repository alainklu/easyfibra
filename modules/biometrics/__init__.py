"""Interfaccia modulo riconoscimento biometrico."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from orchestrator.config import BiometricsModuleConfig, CameraConfig, SystemConfig, load_config
from orchestrator.message_bus import Message, MessageBus
from orchestrator.protocol import BiometricFacePayload, MessageType

logger = logging.getLogger(__name__)


class BiometricsModule:
    """
    Modulo riconoscimento biometrico facciale.

    Integrazione con l'avatar:
    - Pubblica BIOMETRIC_FACE con landmarks e bounding box
    - Pubblica BIOMETRIC_IDENTIFIED quando riconosce un cliente
    - Fornisce immagine per creazione avatar one-shot
    """

    def __init__(self, config: SystemConfig | None = None):
        self.config = config or load_config()
        self._bio_cfg: BiometricsModuleConfig = self.config.modules.biometrics
        self._cam_cfg: CameraConfig = self.config.camera
        self._bus = MessageBus(self.config.orchestrator.event_bus_endpoint, bind=False)
        self._running = False
        self._known_faces: dict[str, np.ndarray] = {}
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def start(self) -> None:
        self._bus.start()
        self._running = True
        logger.info("BiometricsModule avviato")

    def stop(self) -> None:
        self._running = False
        self._bus.stop()

    def enroll(self, client_id: str, image_path: str) -> None:
        """Registra volto cliente per riconoscimento futuro."""
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Immagine non trovata: {image_path}")

        face = self._extract_face(image)
        if face is None:
            raise ValueError(f"Nessun volto rilevato in {image_path}")

        self._known_faces[client_id] = face
        enroll_dir = Path(self.config.paths.data_dir) / "enrolled" / client_id
        enroll_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(enroll_dir / "face.jpg"), face)

        self._bus.publish(
            Message.create(
                MessageType.BIOMETRIC_ENROLL,
                {"client_id": client_id, "image_path": str(enroll_dir / "face.jpg")},
                source="biometrics",
            )
        )
        logger.info("Cliente %s registrato", client_id)

    def _extract_face(self, image: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return image[y : y + h, x : x + w]

    def _match_face(self, face: np.ndarray) -> tuple[str | None, float]:
        """Matching semplificato per demo (sostituire con face_recognition o InsightFace)."""
        if not self._known_faces:
            return None, 0.0

        face_resized = cv2.resize(face, (128, 128))
        face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        best_id, best_score = None, float("inf")

        for client_id, known in self._known_faces.items():
            known_gray = cv2.cvtColor(cv2.resize(known, (128, 128)), cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(face_gray, known_gray)
            score = float(np.mean(diff))
            if score < best_score:
                best_score = score
                best_id = client_id

        confidence = max(0.0, 1.0 - best_score / 128.0)
        if confidence > 0.6:
            return best_id, confidence
        return None, confidence

    def run_loop(self) -> None:
        """Loop acquisizione e riconoscimento facciale."""
        cap = cv2.VideoCapture(self._cam_cfg.device_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cam_cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cam_cfg.height)

        while self._running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))

            for x, y, w, h in faces:
                face_crop = frame[y : y + h, x : x + w]
                client_id, confidence = self._match_face(face_crop)

                payload = BiometricFacePayload(
                    face_id=client_id,
                    bounding_box=[float(x), float(y), float(w), float(h)],
                    confidence=confidence,
                )

                if client_id:
                    enroll_path = (
                        Path(self.config.paths.data_dir) / "enrolled" / client_id / "face.jpg"
                    )
                    payload.image_path = str(enroll_path) if enroll_path.exists() else None

                    self._bus.publish(
                        Message.create(
                            MessageType.BIOMETRIC_IDENTIFIED,
                            {
                                "client_id": client_id,
                                "confidence": confidence,
                                "image_path": payload.image_path,
                            },
                            source="biometrics",
                        )
                    )

                self._bus.publish(
                    Message.create(
                        MessageType.BIOMETRIC_FACE,
                        payload.model_dump(),
                        source="biometrics",
                    )
                )

            time.sleep(1.0 / self._cam_cfg.fps)

        cap.release()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    module = BiometricsModule()
    module.start()

    def _run():
        module.run_loop()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        module.stop()


if __name__ == "__main__":
    main()
