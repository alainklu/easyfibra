"""Schema messaggi e stato sessione avatar.

Contratto IPC condiviso tra orchestratore, biometrico, TTS e modulo avatar.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any
import time
import uuid


class AvatarCommand(str, Enum):
    CREATE_FROM_PHOTO = "create_from_photo"
    LOAD_IDENTITY = "load_identity"
    SET_EXPRESSION = "set_expression"
    SET_GAZE = "set_gaze"
    DRIVE_FRAME = "drive_frame"
    SPEAK_AUDIO = "speak_audio"
    STOP_SPEECH = "stop_speech"
    IDLE = "idle"
    SHUTDOWN = "shutdown"
    PING = "ping"


class AvatarEvent(str, Enum):
    READY = "ready"
    AVATAR_CREATED = "avatar_created"
    FRAME_RENDERED = "frame_rendered"
    SPEECH_STARTED = "speech_started"
    SPEECH_ENDED = "speech_ended"
    ERROR = "error"
    PONG = "pong"


@dataclass
class ExpressionState:
    """Parametri espressione compatibili con prior 3DMM/FLAME."""

    jaw_open: float = 0.0
    smile: float = 0.0
    brow_raise: float = 0.0
    eye_blink_l: float = 0.0
    eye_blink_r: float = 0.0
    # Coefficienti FLAME grezzi (opzionali, lunghezza tipica 50)
    flame_exp: list[float] = field(default_factory=list)

    def smoothed_toward(self, other: "ExpressionState", alpha: float) -> "ExpressionState":
        a = max(0.0, min(1.0, alpha))
        return ExpressionState(
            jaw_open=self.jaw_open * (1 - a) + other.jaw_open * a,
            smile=self.smile * (1 - a) + other.smile * a,
            brow_raise=self.brow_raise * (1 - a) + other.brow_raise * a,
            eye_blink_l=self.eye_blink_l * (1 - a) + other.eye_blink_l * a,
            eye_blink_r=self.eye_blink_r * (1 - a) + other.eye_blink_r * a,
            flame_exp=other.flame_exp or self.flame_exp,
        )


@dataclass
class GazeState:
    """Sguardo normalizzato: yaw/pitch in radianti approssimati, aperture palpebre."""

    yaw: float = 0.0
    pitch: float = 0.0
    left_open: float = 1.0
    right_open: float = 1.0

    def smoothed_toward(self, other: "GazeState", alpha: float) -> "GazeState":
        a = max(0.0, min(1.0, alpha))
        return GazeState(
            yaw=self.yaw * (1 - a) + other.yaw * a,
            pitch=self.pitch * (1 - a) + other.pitch * a,
            left_open=self.left_open * (1 - a) + other.left_open * a,
            right_open=self.right_open * (1 - a) + other.right_open * a,
        )


@dataclass
class AvatarMessage:
    command: str
    payload: dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AvatarMessage":
        return cls(
            command=str(data.get("command", "")),
            payload=dict(data.get("payload") or {}),
            request_id=str(data.get("request_id") or uuid.uuid4().hex),
            ts=float(data.get("ts") or time.time()),
        )


@dataclass
class AvatarEventMessage:
    event: str
    payload: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SessionState:
    identity_id: str | None = None
    photo_path: str | None = None
    speaking: bool = False
    expression: ExpressionState = field(default_factory=ExpressionState)
    gaze: GazeState = field(default_factory=GazeState)
    frames_rendered: int = 0
