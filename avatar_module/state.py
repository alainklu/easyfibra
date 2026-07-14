"""Stato animabile dell'avatar: blendshape, posa della testa, sguardo.

Le espressioni usano un sottoinsieme dei blendshape ARKit (52), che sono lo
standard de-facto supportato sia dai modelli FLAME/3DMM usati da GAGAvatar sia
dai tracker facciali open-source (MediaPipe Face Landmarker li emette
direttamente). Tutti i valori sono normalizzati in [0, 1].
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

# Sottoinsieme ARKit usato dal modulo. Estendibile senza rompere il protocollo:
# i nomi sconosciuti vengono ignorati con un warning, non causano errori.
BLENDSHAPE_NAMES = (
    # bocca / visemi
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    # occhi
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    # sopracciglia
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    # guance / naso
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
)

# Espressioni pronte all'uso: nome -> pesi blendshape.
EXPRESSION_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "happy": {
        "mouthSmileLeft": 0.75,
        "mouthSmileRight": 0.75,
        "cheekSquintLeft": 0.4,
        "cheekSquintRight": 0.4,
        "eyeSquintLeft": 0.2,
        "eyeSquintRight": 0.2,
    },
    "sad": {
        "mouthFrownLeft": 0.6,
        "mouthFrownRight": 0.6,
        "browInnerUp": 0.7,
        "eyeSquintLeft": 0.15,
        "eyeSquintRight": 0.15,
    },
    "surprised": {
        "jawOpen": 0.45,
        "eyeWideLeft": 0.8,
        "eyeWideRight": 0.8,
        "browInnerUp": 0.6,
        "browOuterUpLeft": 0.6,
        "browOuterUpRight": 0.6,
    },
    "angry": {
        "browDownLeft": 0.8,
        "browDownRight": 0.8,
        "noseSneerLeft": 0.4,
        "noseSneerRight": 0.4,
        "mouthPressLeft": 0.5,
        "mouthPressRight": 0.5,
    },
    "thinking": {
        "browInnerUp": 0.35,
        "browOuterUpLeft": 0.45,
        "mouthPressLeft": 0.4,
        "mouthPressRight": 0.4,
        "eyeSquintLeft": 0.25,
    },
    "listening": {
        "browInnerUp": 0.2,
        "mouthSmileLeft": 0.25,
        "mouthSmileRight": 0.25,
    },
}


class BlendShapes(dict):
    """Mappa nome blendshape -> peso in [0, 1]."""

    def __init__(self, values: dict[str, float] | None = None):
        super().__init__()
        if values:
            for name, weight in values.items():
                self.set(name, weight)

    def set(self, name: str, weight: float) -> None:
        if name in BLENDSHAPE_NAMES:
            self[name] = min(1.0, max(0.0, float(weight)))

    def lerp_towards(self, target: "BlendShapes", alpha: float) -> None:
        """Interpola verso `target` (smoothing esponenziale per-frame)."""
        alpha = min(1.0, max(0.0, alpha))
        names = set(self) | set(target)
        for name in names:
            current = self.get(name, 0.0)
            wanted = target.get(name, 0.0)
            value = current + (wanted - current) * alpha
            if value < 1e-4:
                self.pop(name, None)
            else:
                self[name] = value

    @classmethod
    def from_preset(cls, name: str) -> "BlendShapes":
        if name not in EXPRESSION_PRESETS:
            raise KeyError(
                f"Espressione sconosciuta: {name!r}. "
                f"Disponibili: {sorted(EXPRESSION_PRESETS)}"
            )
        return cls(EXPRESSION_PRESETS[name])


@dataclass
class HeadPose:
    """Rotazione della testa in gradi (convenzione: yaw+ = sinistra dell'avatar)."""

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def clamp(self, max_yaw: float, max_pitch: float, max_roll: float = 15.0) -> None:
        self.yaw = min(max_yaw, max(-max_yaw, self.yaw))
        self.pitch = min(max_pitch, max(-max_pitch, self.pitch))
        self.roll = min(max_roll, max(-max_roll, self.roll))

    def lerp_towards(self, target: "HeadPose", alpha: float) -> None:
        self.yaw += (target.yaw - self.yaw) * alpha
        self.pitch += (target.pitch - self.pitch) * alpha
        self.roll += (target.roll - self.roll) * alpha


@dataclass
class GazeTarget:
    """Direzione dello sguardo, normalizzata: (0,0) = centro schermo."""

    x: float = 0.0  # -1 (sinistra) .. +1 (destra)
    y: float = 0.0  # -1 (basso) .. +1 (alto)

    def lerp_towards(self, target: "GazeTarget", alpha: float) -> None:
        self.x += (target.x - self.x) * alpha
        self.y += (target.y - self.y) * alpha


@dataclass
class AvatarState:
    """Stato completo dell'avatar, aggiornato dall'engine ad ogni frame."""

    blendshapes: BlendShapes = field(default_factory=BlendShapes)
    head_pose: HeadPose = field(default_factory=HeadPose)
    gaze: GazeTarget = field(default_factory=GazeTarget)
    speaking: bool = False
    expression: str = "neutral"
    timestamp: float = field(default_factory=time.monotonic)

    def snapshot(self) -> dict:
        """Serializzazione JSON-safe (per il canale eventi ZeroMQ)."""
        return {
            "blendshapes": dict(self.blendshapes),
            "head_pose": asdict(self.head_pose),
            "gaze": asdict(self.gaze),
            "speaking": self.speaking,
            "expression": self.expression,
            "timestamp": self.timestamp,
        }
