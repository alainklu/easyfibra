"""Protocollo messaggi ZeroMQ per comunicazione inter-modulo."""

from __future__ import annotations

import json
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MessageType(str, Enum):
    # Avatar
    AVATAR_CREATE = "avatar.create"
    AVATAR_EXPRESSION = "avatar.expression"
    AVATAR_FRAME = "avatar.frame"
    AVATAR_STATUS = "avatar.status"
    AVATAR_GAZE = "avatar.gaze"

    # TTS
    TTS_AUDIO = "tts.audio"
    TTS_PHONEMES = "tts.phonemes"
    TTS_START = "tts.start"
    TTS_END = "tts.end"

    # Biometrics
    BIOMETRIC_FACE = "biometric.face"
    BIOMETRIC_IDENTIFIED = "biometric.identified"
    BIOMETRIC_ENROLL = "biometric.enroll"

    # Control
    CONTROL_COMMAND = "control.command"
    CONTROL_RESPONSE = "control.response"
    SYSTEM_HEARTBEAT = "system.heartbeat"


class Message(BaseModel):
    type: MessageType
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)
    correlation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str = "unknown"

    def to_bytes(self) -> bytes:
        return json.dumps(self.model_dump(), default=str).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> Message:
        return cls.model_validate(json.loads(data.decode("utf-8")))

    @classmethod
    def create(
        cls,
        msg_type: MessageType,
        payload: dict[str, Any] | None = None,
        source: str = "unknown",
        correlation_id: str | None = None,
    ) -> Message:
        return cls(
            type=msg_type,
            payload=payload or {},
            source=source,
            correlation_id=correlation_id or str(uuid.uuid4()),
        )


# --- Payload helpers ---


class AvatarCreatePayload(BaseModel):
    """Crea avatar 3D da foto cliente."""

    image_path: str
    client_id: str | None = None
    force_rebuild: bool = False


class ExpressionPayload(BaseModel):
    """Parametri espressione facciale (landmarks MediaPipe o FLAME)."""

    landmarks: list[list[float]] | None = None
    blendshapes: dict[str, float] | None = None
    head_pose: dict[str, float] | None = None  # pitch, yaw, roll
    frame_id: int = 0


class GazePayload(BaseModel):
    """Tracking oculare."""

    left_iris: list[float]  # [x, y, z] normalizzato
    right_iris: list[float]
    gaze_direction: list[float] | None = None  # [x, y, z]
    confidence: float = 1.0


class TtsAudioPayload(BaseModel):
    """Audio TTS per sincronizzazione labiale."""

    audio_path: str
    text: str = ""
    sample_rate: int = 22050
    duration_ms: float = 0.0
    phonemes: list[dict[str, Any]] | None = None


class BiometricFacePayload(BaseModel):
    """Dati volto da modulo biometrico."""

    face_id: str | None = None
    landmarks: list[list[float]] | None = None
    bounding_box: list[float] | None = None  # x, y, w, h
    confidence: float = 0.0
    image_path: str | None = None


class ControlCommandPayload(BaseModel):
    """Comandi orchestratore."""

    command: str  # start, stop, pause, create_avatar, set_expression
    params: dict[str, Any] = Field(default_factory=dict)
