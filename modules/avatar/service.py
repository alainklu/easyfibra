"""Servizio avatar principale: integra engine, tracking, lip-sync e rendering."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from modules.avatar.eye_tracker import EyeTracker
from modules.avatar.face_tracker import FaceTracker
from modules.avatar.gagavatar_engine import GAGAvatarEngine
from modules.avatar.lip_sync import LipSyncEngine
from modules.avatar.renderer import AvatarRenderer
from orchestrator.config import SystemConfig, load_config
from orchestrator.message_bus import Message, MessageBus, heartbeat_publisher
from orchestrator.protocol import (
    AvatarCreatePayload,
    BiometricFacePayload,
    GazePayload,
    MessageType,
    TtsAudioPayload,
)

logger = logging.getLogger(__name__)


class FallbackAvatarEngine:
    """Engine fallback 2D quando GAGAvatar non è installato (sviluppo/demo)."""

    def __init__(self):
        self._identity_frame: np.ndarray | None = None
        self._client_id: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._identity_frame is not None

    def create_from_image(self, image_path: str, client_id: str | None = None) -> None:
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Impossibile caricare: {image_path}")
        self._identity_frame = frame
        self._client_id = client_id

    def render_frame(
        self,
        driver_image: np.ndarray | None = None,
        expression_params: dict | None = None,
        **_kwargs,
    ) -> np.ndarray | None:
        if self._identity_frame is None:
            return None

        output = self._identity_frame.copy()
        h, w = output.shape[:2]

        if expression_params:
            pose = expression_params.get("head_pose", {})
            yaw = pose.get("yaw", 0.0)
            M = cv2.getRotationMatrix2D((w // 2, h // 2), yaw * 0.5, 1.0)
            output = cv2.warpAffine(output, M, (w, h))

            blendshapes = expression_params.get("blendshapes", {})
            mouth_open = blendshapes.get("jawOpen", 0.0)
            if mouth_open > 0.1:
                cx, cy = w // 2, int(h * 0.72)
                cv2.ellipse(
                    output, (cx, cy),
                    (int(w * 0.06), int(h * 0.02 * (1 + mouth_open))),
                    0, 0, 360, (30, 20, 20), -1,
                )

        if driver_image is not None:
            driver_small = cv2.resize(driver_image, (w // 4, h // 4))
            output[h - h // 4 :, w - w // 4 :] = driver_small

        return output


class AvatarService:
    """
    Modulo avatar 3D per umanoide interattivo.

    Pipeline:
    1. Riceve foto cliente (camera/biometrico) → crea avatar GAGAvatar
    2. Tracking facciale real-time → guida espressioni avatar
    3. Audio TTS → Wav2Lip sincronizza labbra
    4. Eye tracking → sincronizza sguardo
    5. Rendering real-time su monitor 40\"
    """

    def __init__(self, config: SystemConfig | None = None):
        self.config = config or load_config()
        avatar_cfg = self.config.modules.avatar

        self._gagavatar = GAGAvatarEngine(avatar_cfg.gagavatar)
        self._fallback = FallbackAvatarEngine()
        self._use_gagavatar = avatar_cfg.engine == "gagavatar"

        self._face_tracker = (
            FaceTracker(avatar_cfg.face_tracking) if avatar_cfg.face_tracking.enabled else None
        )
        self._eye_tracker = (
            EyeTracker(avatar_cfg.eye_tracking) if avatar_cfg.eye_tracking.enabled else None
        )
        self._lip_sync = LipSyncEngine(avatar_cfg.lip_sync)
        self._renderer = AvatarRenderer(self.config.display)

        self._bus = MessageBus(self.config.orchestrator.event_bus_endpoint, bind=False)
        self._running = False
        self._camera: cv2.VideoCapture | None = None
        self._pending_audio: str | None = None
        self._audio_envelope: list[float] = []
        self._audio_frame_idx = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        """Avvia il servizio avatar e si connette al bus eventi."""
        self._register_handlers()
        self._bus.start()
        heartbeat_publisher(self._bus, source="avatar")
        self._running = True
        logger.info("AvatarService avviato (engine=%s)", self.config.modules.avatar.engine)

    def stop(self) -> None:
        self._running = False
        if self._camera:
            self._camera.release()
        if self._face_tracker:
            self._face_tracker.close()
        if self._eye_tracker:
            self._eye_tracker.close()
        self._renderer.close()
        self._bus.stop()

    def _register_handlers(self) -> None:
        self._bus.subscribe(MessageType.AVATAR_CREATE, self._on_avatar_create)
        self._bus.subscribe(MessageType.TTS_AUDIO, self._on_tts_audio)
        self._bus.subscribe(MessageType.BIOMETRIC_FACE, self._on_biometric_face)
        self._bus.subscribe(MessageType.BIOMETRIC_IDENTIFIED, self._on_biometric_identified)

    def _on_avatar_create(self, message: Message) -> None:
        payload = AvatarCreatePayload.model_validate(message.payload)
        try:
            self.create_avatar(payload.image_path, payload.client_id)
            self._publish_status("ready", f"Avatar creato da {payload.image_path}")
        except Exception as exc:
            logger.error("Errore creazione avatar: %s", exc)
            self._publish_status("error", str(exc))

    def _on_tts_audio(self, message: Message) -> None:
        payload = TtsAudioPayload.model_validate(message.payload)
        with self._lock:
            self._pending_audio = payload.audio_path
            self._audio_envelope = self._lip_sync.get_audio_energy_envelope(payload.audio_path)
            self._audio_frame_idx = 0
        logger.info("Audio TTS ricevuto: %s (%s)", payload.text[:50], payload.audio_path)

    def _on_biometric_face(self, message: Message) -> None:
        payload = BiometricFacePayload.model_validate(message.payload)
        if payload.image_path and not self._is_avatar_ready():
            try:
                self.create_avatar(payload.image_path, payload.face_id)
            except Exception as exc:
                logger.error("Auto-creazione avatar da biometrico fallita: %s", exc)

    def _on_biometric_identified(self, message: Message) -> None:
        client_id = message.payload.get("client_id") or message.payload.get("face_id")
        image_path = message.payload.get("image_path")
        if image_path and client_id:
            try:
                self.create_avatar(image_path, client_id)
                self._publish_status("ready", f"Cliente {client_id} identificato")
            except Exception as exc:
                logger.error("Errore avatar per cliente identificato: %s", exc)

    def create_avatar(self, image_path: str, client_id: str | None = None) -> None:
        """Crea avatar 3D da foto del cliente."""
        dest = Path(self.config.paths.avatars_dir) / (client_id or "default")
        dest.mkdir(parents=True, exist_ok=True)

        import shutil
        saved_path = dest / Path(image_path).name
        if Path(image_path).resolve() != saved_path.resolve():
            shutil.copy2(image_path, saved_path)

        if self._use_gagavatar and self._gagavatar.is_available:
            self._gagavatar.create_from_image(str(saved_path), client_id)
        else:
            self._fallback.create_from_image(str(saved_path), client_id)
            if self._use_gagavatar:
                logger.warning("GAGAvatar non disponibile, uso fallback 2D")

        self._publish_status("created", f"Avatar salvato in {dest}")

    def _is_avatar_ready(self) -> bool:
        if self._use_gagavatar and self._gagavatar.state:
            return self._gagavatar.state.is_ready
        return self._fallback.is_ready

    def _publish_status(self, status: str, detail: str = "") -> None:
        self._bus.publish(
            Message.create(
                MessageType.AVATAR_STATUS,
                {"status": status, "detail": detail},
                source="avatar",
            )
        )

    def run_loop(self) -> None:
        """
        Loop principale real-time:
        camera → tracking → rendering avatar → display
        """
        cam_cfg = self.config.camera
        self._camera = cv2.VideoCapture(cam_cfg.device_id)
        self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.width)
        self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)
        self._camera.set(cv2.CAP_PROP_FPS, cam_cfg.fps)

        fps_target = self.config.display.fps_target
        frame_time = 1.0 / fps_target

        logger.info("Loop rendering avviato (target %d FPS)", fps_target)

        while self._running:
            loop_start = time.time()

            ret, frame = self._camera.read()
            if not ret:
                logger.warning("Frame camera non disponibile")
                time.sleep(0.1)
                continue

            expression_params = self._track_frame(frame)
            avatar_frame = self._render_avatar(frame, expression_params)

            if avatar_frame is not None:
                if not self._renderer.render(avatar_frame):
                    break
                self._publish_frame(avatar_frame)

            elapsed = time.time() - loop_start
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

        self.stop()

    def _track_frame(self, frame: np.ndarray) -> dict:
        """Esegue face + eye tracking su frame camera."""
        params: dict = {}

        if self._face_tracker:
            face_result = self._face_tracker.process(frame)
            if face_result.detected:
                params["landmarks"] = (
                    face_result.landmarks.tolist() if face_result.landmarks is not None else None
                )
                params["blendshapes"] = face_result.blendshapes
                params["head_pose"] = face_result.head_pose

                self._bus.publish(
                    Message.create(
                        MessageType.AVATAR_EXPRESSION,
                        {
                            "blendshapes": face_result.blendshapes,
                            "head_pose": face_result.head_pose,
                        },
                        source="avatar",
                    )
                )

        if self._eye_tracker:
            gaze_result = self._eye_tracker.process(frame)
            if gaze_result.detected:
                gaze_payload = GazePayload(
                    left_iris=gaze_result.left_iris.tolist(),
                    right_iris=gaze_result.right_iris.tolist(),
                    gaze_direction=gaze_result.gaze_direction.tolist()
                    if gaze_result.gaze_direction is not None
                    else None,
                    confidence=gaze_result.confidence,
                )
                params["gaze"] = gaze_payload.model_dump()
                self._bus.publish(
                    Message.create(
                        MessageType.AVATAR_GAZE,
                        gaze_payload.model_dump(),
                        source="avatar",
                    )
                )

        return params

    def _render_avatar(self, driver_frame: np.ndarray, expression_params: dict) -> np.ndarray | None:
        """Renderizza frame avatar con espressioni e lip-sync."""
        avatar_frame = None

        if self._use_gagavatar and self._gagavatar.state and self._gagavatar.state.is_ready:
            avatar_frame = self._gagavatar.render_frame(
                driver_image=driver_frame,
                expression_params=expression_params,
            )

        if avatar_frame is None and self._fallback.is_ready:
            avatar_frame = self._fallback.render_frame(
                driver_image=driver_frame,
                expression_params=expression_params,
            )

        if avatar_frame is None:
            avatar_frame = driver_frame

        avatar_frame = self._apply_lip_sync(avatar_frame)
        avatar_frame = self._apply_gaze(avatar_frame, expression_params.get("gaze"))
        return avatar_frame

    def _apply_lip_sync(self, frame: np.ndarray) -> np.ndarray:
        """Applica sincronizzazione labiale da audio TTS."""
        with self._lock:
            if self._audio_envelope and self._audio_frame_idx < len(self._audio_envelope):
                mouth_open = self._audio_envelope[self._audio_frame_idx]
                self._audio_frame_idx += 1

                h, w = frame.shape[:2]
                if mouth_open > 0.05:
                    cx, cy = w // 2, int(h * 0.72)
                    cv2.ellipse(
                        frame, (cx, cy),
                        (int(w * 0.05 * (1 + mouth_open)), int(h * 0.015 * (1 + mouth_open * 2))),
                        0, 0, 360, (25, 15, 15), -1,
                    )

            if self._pending_audio and self._lip_sync.is_available:
                synced = self._lip_sync.sync(frame, self._pending_audio)
                if synced is not None and isinstance(synced, np.ndarray):
                    frame = synced
                self._pending_audio = None

        return frame

    def _apply_gaze(self, frame: np.ndarray, gaze: dict | None) -> np.ndarray:
        """Applica offset sguardo basato su eye tracking."""
        if not gaze or not gaze.get("gaze_direction"):
            return frame

        direction = gaze["gaze_direction"]
        h, w = frame.shape[:2]
        offset_x = int(direction[0] * w * 0.02)
        offset_y = int(direction[1] * h * 0.02)

        if abs(offset_x) > 1 or abs(offset_y) > 1:
            M = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        return frame

    def _publish_frame(self, frame: np.ndarray) -> None:
        """Pubblica metadata frame (non il frame raw per performance)."""
        self._bus.publish(
            Message.create(
                MessageType.AVATAR_FRAME,
                {"width": frame.shape[1], "height": frame.shape[0], "timestamp": time.time()},
                source="avatar",
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Modulo Avatar 3D Umanoide")
    parser.add_argument("--config", default=None, help="Path config YAML")
    parser.add_argument(
        "--create-from",
        metavar="IMAGE",
        help="Crea avatar da immagine e avvia rendering",
    )
    parser.add_argument("--client-id", default=None, help="ID cliente")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    service = AvatarService(config)
    service.start()

    if args.create_from:
        service.create_avatar(args.create_from, args.client_id)

    def _shutdown(signum, frame):
        logger.info("Shutdown signal ricevuto")
        service.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    service.run_loop()


if __name__ == "__main__":
    main()
