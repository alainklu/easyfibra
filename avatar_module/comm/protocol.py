"""Protocollo dei messaggi ZeroMQ tra orchestratore e modulo avatar.

Tre canali:
- COMANDI (REQ/REP, JSON): l'orchestratore invia comandi e riceve ack/risposta.
- EVENTI (PUB/SUB, JSON): il modulo pubblica stato e eventi (persona rilevata,
  inizio/fine parlato, avatar pronto). Topic = campo "event".
- AUDIO (PUSH/PULL, binario): il TTS invia lo stream PCM mentre sintetizza.
  Frame = header JSON (una riga, UTF-8, terminata da b"\n") + payload PCM.

Comandi supportati (campo "cmd"):
- ping                                        -> {"ok": true, "pong": ...}
- get_state                                   -> snapshot AvatarState
- set_expression {"name": "happy"}
- set_blendshapes {"values": {"jawOpen": 0.4}}
- set_gaze {"x": 0.2, "y": -0.1} | {"x": null} per tornare in automatico
- set_head_pose {"yaw": 10, "pitch": 0, "roll": 0} | {"yaw": null} automatico
- set_mirror_user {"enabled": true}
- generate_avatar {"image_path": "...", "avatar_id": "..."} (o "from_camera": true)
- load_avatar {"avatar_id": "..."}
- speak_start {"sample_rate": 16000}          -> prepara il lip-sync allo stream
- speak_end
- shutdown
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

PROTOCOL_VERSION = 1

VALID_COMMANDS = frozenset({
    "ping",
    "get_state",
    "set_expression",
    "set_blendshapes",
    "set_gaze",
    "set_head_pose",
    "set_mirror_user",
    "generate_avatar",
    "load_avatar",
    "speak_start",
    "speak_end",
    "shutdown",
})


@dataclass
class Command:
    cmd: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        return json.dumps({"v": PROTOCOL_VERSION, "cmd": self.cmd, **self.args}).encode()


@dataclass
class Event:
    """Evento pubblicato sul canale PUB. Il topic e il nome dell'evento."""

    event: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_multipart(self) -> list[bytes]:
        return [
            self.event.encode(),
            json.dumps({"v": PROTOCOL_VERSION, "event": self.event, **self.data}).encode(),
        ]


def parse_command(raw: bytes) -> Command:
    """Valida e decodifica un comando JSON; solleva ValueError se malformato."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Comando non valido (JSON malformato): {exc}") from exc
    if not isinstance(data, dict) or "cmd" not in data:
        raise ValueError("Comando non valido: manca il campo 'cmd'")
    cmd = data.pop("cmd")
    data.pop("v", None)
    if cmd not in VALID_COMMANDS:
        raise ValueError(
            f"Comando sconosciuto: {cmd!r}. Validi: {sorted(VALID_COMMANDS)}"
        )
    return Command(cmd=cmd, args=data)


def ok(**data: Any) -> bytes:
    return json.dumps({"ok": True, **data}).encode()


def error(message: str) -> bytes:
    return json.dumps({"ok": False, "error": message}).encode()


def parse_audio_frame(parts: list[bytes]) -> tuple[dict, bytes]:
    """Decodifica un frame audio multipart: [header JSON, payload PCM]."""
    if len(parts) != 2:
        raise ValueError(f"Frame audio: attese 2 parti, ricevute {len(parts)}")
    header = json.loads(parts[0].decode("utf-8"))
    return header, parts[1]


def make_audio_frame(pcm: bytes, sample_rate: int, dtype: str = "int16", final: bool = False) -> list[bytes]:
    header = json.dumps(
        {"sample_rate": sample_rate, "dtype": dtype, "final": final}
    ).encode()
    return [header, pcm]
