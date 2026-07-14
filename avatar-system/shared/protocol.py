"""Contratto comune tra orchestratore, renderer avatar e dispositivi."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import time
from typing import Any


class AvatarState(str, Enum):
    IDLE = "IDLE"
    DETECTING = "DETECTING"
    WATCHING = "WATCHING"
    INTERACTING = "INTERACTING"
    SPEAKING = "SPEAKING"


class Emotion(str, Enum):
    HAPPY = "happy"
    NEUTRAL = "neutral"
    SURPRISED = "surprised"
    SAD = "sad"


@dataclass(frozen=True)
class AvatarCommand:
    kind: str
    payload: dict[str, Any]
    timestamp: float

    @classmethod
    def create(cls, kind: str, **payload: Any) -> "AvatarCommand":
        return cls(kind=kind, payload=payload, timestamp=time.time())

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> "AvatarCommand":
        data = json.loads(raw)
        return cls(kind=data["kind"], payload=data.get("payload", {}), timestamp=data["timestamp"])
