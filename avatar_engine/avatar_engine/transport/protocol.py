"""Schema dei messaggi scambiati sul bus ZeroMQ tra il modulo Python e i renderer
(Unity oppure un viewer Python puro per il 3D Gaussian Splatting).

Il protocollo e' deliberatamente semplice (JSON su frame ZMQ multipart
``[topic, payload]``) per rimanere facilmente ispezionabile/debuggabile e
indipendente dal linguaggio del renderer (Unity/C#, Python, ecc.).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal, TypeVar

T = TypeVar("T", bound="_JsonMessage")


class ProtocolError(ValueError):
    """Errore di (de)serializzazione di un messaggio del protocollo avatar."""


@dataclass
class _JsonMessage:
    """Mixin con (de)serializzazione JSON condivisa dai messaggi del protocollo."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def to_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        try:
            return cls(**data)
        except TypeError as exc:
            raise ProtocolError(f"payload non valido per {cls.__name__}: {exc}") from exc

    @classmethod
    def from_json(cls: type[T], raw: str) -> T:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"JSON non valido: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_bytes(cls: type[T], raw: bytes) -> T:
        return cls.from_json(raw.decode("utf-8"))


@dataclass
class AvatarStateMessage(_JsonMessage):
    """Stato dell'avatar pubblicato ad alta frequenza (30-60 Hz) verso il renderer.

    ``head_yaw_deg``/``head_pitch_deg``/``head_roll_deg``: orientamento della testa.
    ``gaze_x``/``gaze_y``: direzione dello sguardo normalizzata in [-1, 1].
    ``blendshapes``: pesi delle espressioni facciali (nome -> peso in [0, 1]).
    ``mouth_open``: apertura della bocca in [0, 1] guidata dal lipsync.
    """

    seq: int
    timestamp: float
    avatar_id: str | None = None
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    head_roll_deg: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    mouth_open: float = 0.0
    blendshapes: dict[str, float] = field(default_factory=dict)


@dataclass
class ControlCommand(_JsonMessage):
    """Comando di controllo (enroll, caricamento avatar, espressione, speak, ...)."""

    VALID_COMMANDS: ClassVar[set[str]] = {
        "load_avatar",
        "enroll_from_image",
        "set_expression",
        "speak_start",
        "speak_stop",
        "set_follow_enabled",
        "set_gaze_target",
        "reset_pose",
        "shutdown",
    }

    command: str
    request_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.command not in self.VALID_COMMANDS:
            raise ProtocolError(
                f"comando '{self.command}' non riconosciuto. "
                f"Comandi validi: {sorted(self.VALID_COMMANDS)}"
            )


@dataclass
class TtsAudioChunkMessage(_JsonMessage):
    """Chunk audio pubblicato dal modulo TTS dell'orchestratore, consumato dal
    lipsync realtime dell'avatar.

    Il PCM e' trasportato come base64 di sample ``float32`` mono in [-1, 1]
    (little-endian) per rimanere un formato semplice e indipendente dal
    linguaggio del produttore. Se il TTS del sistema usa un protocollo audio
    diverso (es. gRPC streaming, shared memory, WebRTC), adattare
    :mod:`avatar_engine.integrations.tts_client` mantenendo la stessa interfaccia
    a valle (``TtsAudioSource``) senza toccare il resto della pipeline.
    """

    seq: int
    timestamp: float
    sample_rate: int
    pcm_base64: str
    is_final: bool = False
    utterance_id: str | None = None


@dataclass
class BiometricIdentityMessage(_JsonMessage):
    """Evento di identificazione pubblicato dal modulo di riconoscimento biometrico.

    ``track_x``/``track_y`` (opzionali, in [-1, 1]) indicano la posizione della
    persona nel campo visivo della camera biometrica, usata per orientare lo
    sguardo dell'avatar anche quando la persona non e' ben inquadrata dalla
    telecamera dedicata al head-pose tracking dell'avatar.
    """

    timestamp: float
    person_id: str | None
    confidence: float = 0.0
    is_known: bool = False
    display_name: str | None = None
    track_x: float | None = None
    track_y: float | None = None


@dataclass
class EventMessage(_JsonMessage):
    """Evento/telemetria riportato dal renderer verso il processo Python."""

    event: str
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)
    level: Literal["debug", "info", "warning", "error"] = "info"


def encode_message(message: _JsonMessage, topic: str) -> list[bytes]:
    """Codifica un messaggio del protocollo come frame ZMQ multipart ``[topic, payload]``."""

    return [topic.encode("utf-8"), message.to_bytes()]


def decode_message(frames: list[bytes], message_cls: type[T]) -> tuple[str, T]:
    """Decodifica un frame ZMQ multipart ``[topic, payload]`` nel tipo richiesto."""

    if len(frames) != 2:
        raise ProtocolError(f"attesi 2 frame [topic, payload], ricevuti {len(frames)}")
    topic = frames[0].decode("utf-8")
    payload = message_cls.from_bytes(frames[1])
    return topic, payload
