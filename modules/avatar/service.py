"""Servizio avatar: orchestra backend, lip-sync, tracking e IPC."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from modules.avatar.backends import create_backend
from modules.avatar.config import AvatarConfig, load_config
from modules.avatar.display import KioskDisplay
from modules.avatar.ipc import AvatarZmqServer
from modules.avatar.lipsync import create_lipsync_engine
from modules.avatar.protocol import (
    AvatarCommand,
    AvatarEvent,
    AvatarEventMessage,
    AvatarMessage,
    ExpressionState,
    GazeState,
    SessionState,
)
from modules.avatar.tracking import FaceDriver

logger = logging.getLogger(__name__)


class AvatarService:
    def __init__(self, config: AvatarConfig | None = None) -> None:
        self.config = config or load_config()
        self.backend = create_backend(self.config)
        self.lipsync = create_lipsync_engine(self.config.lipsync)
        self.session = SessionState()
        self.display = KioskDisplay(self.config)
        self.face_driver = FaceDriver(
            camera_index=self.config.tracking.camera_index,
            expression_smoothing=self.config.tracking.expression_smoothing,
            eye_enabled=self.config.tracking.eye_enabled,
            gaze_smoothing=self.config.tracking.gaze_smoothing,
        )
        self._zmq: AvatarZmqServer | None = None
        self._render_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    def start(self, enable_display: bool = True, enable_ipc: bool = True) -> None:
        if enable_display:
            self.display.open()
        if enable_ipc:
            self._zmq = AvatarZmqServer(self.config.ipc, self.handle_message)
            self._zmq.start()
            self._publish(
                AvatarEventMessage(
                    event=AvatarEvent.READY.value,
                    payload={"backend": self.backend.name},
                )
            )
        self._stop.clear()
        self._render_thread = threading.Thread(
            target=self._render_loop, name="avatar-render", daemon=True
        )
        self._render_thread.start()
        logger.info("AvatarService avviato (backend=%s)", self.backend.name)

    def stop(self) -> None:
        self._stop.set()
        if self._render_thread and self._render_thread.is_alive():
            self._render_thread.join(timeout=2.0)
        if self._zmq:
            self._zmq.stop()
        self.face_driver.close()
        self.backend.close()
        self.display.close()

    def handle_message(self, msg: AvatarMessage) -> dict[str, Any]:
        cmd = msg.command
        payload = msg.payload
        with self._lock:
            if cmd == AvatarCommand.PING.value:
                return {"event": AvatarEvent.PONG.value}

            if cmd == AvatarCommand.CREATE_FROM_PHOTO.value:
                return self._create_from_photo(payload, msg.request_id)

            if cmd == AvatarCommand.LOAD_IDENTITY.value:
                identity = str(payload["identity_id"])
                result = self.backend.load_identity(identity)
                self.session.identity_id = identity
                self.session.photo_path = result.get("source")
                return result

            if cmd == AvatarCommand.SET_EXPRESSION.value:
                expr = ExpressionState(**{
                    k: payload[k]
                    for k in ExpressionState.__dataclass_fields__
                    if k in payload
                })
                self.session.expression = self.session.expression.smoothed_toward(
                    expr, self.config.tracking.expression_smoothing
                )
                self.backend.set_expression(self.session.expression)
                return {"expression": self.session.expression.__dict__}

            if cmd == AvatarCommand.SET_GAZE.value:
                gaze = GazeState(**{
                    k: payload[k]
                    for k in GazeState.__dataclass_fields__
                    if k in payload
                })
                self.session.gaze = self.session.gaze.smoothed_toward(
                    gaze, self.config.tracking.gaze_smoothing
                )
                self.backend.set_gaze(self.session.gaze)
                return {"gaze": self.session.gaze.__dict__}

            if cmd == AvatarCommand.DRIVE_FRAME.value:
                path = str(payload["image_path"])
                expr = self.face_driver.estimate_from_path(path)
                self.session.expression = expr
                self.backend.set_expression(expr)
                self.backend.drive_from_image(path)
                if self.face_driver.eye_tracker is not None:
                    import cv2

                    frame = cv2.imread(path)
                    if frame is not None:
                        gaze = self.face_driver.eye_tracker.estimate_from_bgr(frame)
                        self.session.gaze = gaze
                        self.backend.set_gaze(gaze)
                return {
                    "expression": expr.__dict__,
                    "gaze": self.session.gaze.__dict__,
                }

            if cmd == AvatarCommand.SPEAK_AUDIO.value:
                return self._speak_audio(payload, msg.request_id)

            if cmd == AvatarCommand.STOP_SPEECH.value:
                self.session.speaking = False
                self.backend.end_speech()
                self._publish(
                    AvatarEventMessage(
                        event=AvatarEvent.SPEECH_ENDED.value,
                        request_id=msg.request_id,
                    )
                )
                return {"speaking": False}

            if cmd == AvatarCommand.IDLE.value:
                self.session.speaking = False
                self.backend.end_speech()
                idle = ExpressionState(smile=0.08)
                self.session.expression = idle
                self.backend.set_expression(idle)
                return {"idle": True}

            if cmd == AvatarCommand.SHUTDOWN.value:
                threading.Thread(target=self.stop, daemon=True).start()
                return {"shutdown": True}

            raise ValueError(f"Comando sconosciuto: {cmd}")

    def _create_from_photo(self, payload: dict[str, Any], request_id: str) -> dict[str, Any]:
        photo = str(payload.get("photo_path") or payload.get(self.config.biometric.photo_field))
        identity = str(payload.get("identity_id") or Path(photo).stem)
        result = self.backend.create_from_photo(photo, identity)
        self.session.identity_id = identity
        self.session.photo_path = photo
        self._publish(
            AvatarEventMessage(
                event=AvatarEvent.AVATAR_CREATED.value,
                payload=result,
                request_id=request_id,
            )
        )
        return result

    def _speak_audio(self, payload: dict[str, Any], request_id: str) -> dict[str, Any]:
        audio = str(payload["audio_path"])
        if not self.session.photo_path and not self.session.identity_id:
            raise RuntimeError("Nessun avatar caricato per il lip-sync")
        face = self.session.photo_path
        if face is None and self.session.identity_id:
            face = str(self.config.identity_path / self.session.identity_id / "source.jpg")
        assert face is not None
        out = Path(payload.get("output_path") or f"assets/audio/{self.session.identity_id}_lipsync.mp4")
        self.session.speaking = True
        self.backend.begin_speech(audio)
        self._publish(
            AvatarEventMessage(
                event=AvatarEvent.SPEECH_STARTED.value,
                payload={"audio_path": audio},
                request_id=request_id,
            )
        )
        video = self.lipsync.sync(face, audio, out)
        # Durante il parlato alza jaw_open in modo tipico TTS
        self.session.expression = ExpressionState(
            jaw_open=0.4,
            smile=self.session.expression.smile,
            brow_raise=self.session.expression.brow_raise,
        )
        self.backend.set_expression(self.session.expression)
        return {"video_path": str(video), "speaking": True}

    def _render_loop(self) -> None:
        period = 1.0 / max(self.config.default_fps, 1)
        while not self._stop.is_set():
            started = time.time()
            with self._lock:
                frame = self.backend.render()
                self.session.frames_rendered += 1
            if not self.display.show(frame.image):
                self._stop.set()
                break
            elapsed = time.time() - started
            time.sleep(max(0.0, period - elapsed))

    def _publish(self, event: AvatarEventMessage) -> None:
        if self._zmq:
            self._zmq.publish(event)

    # --- API Python diretta (senza ZMQ) per orchestratore in-process ---

    def create_from_photo(self, photo_path: str, identity_id: str | None = None) -> dict[str, Any]:
        return self.handle_message(
            AvatarMessage(
                command=AvatarCommand.CREATE_FROM_PHOTO.value,
                payload={"photo_path": photo_path, "identity_id": identity_id or Path(photo_path).stem},
            )
        )

    def speak(self, audio_path: str) -> dict[str, Any]:
        return self.handle_message(
            AvatarMessage(
                command=AvatarCommand.SPEAK_AUDIO.value,
                payload={"audio_path": audio_path},
            )
        )

    def on_biometric_match(self, face_crop_path: str, identity_id: str) -> dict[str, Any]:
        """Hook integrazione riconoscimento biometrico."""
        action = self.config.biometric.on_identity_match
        if action == "create_or_load_avatar":
            ident_dir = self.config.identity_path / identity_id / "source.jpg"
            if ident_dir.is_file():
                return self.handle_message(
                    AvatarMessage(
                        command=AvatarCommand.LOAD_IDENTITY.value,
                        payload={"identity_id": identity_id},
                    )
                )
            return self.create_from_photo(face_crop_path, identity_id)
        raise ValueError(f"Azione biometrico sconosciuta: {action}")
