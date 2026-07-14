"""Stato mutabile dell'avatar e composizione del messaggio di stato per il bus ZMQ.

``AvatarState`` e' l'unica fonte di verita' aggiornata dai vari controller
(head-pose follow, gaze/eye tracking, espressioni, lipsync) e serializzata
verso il renderer ad ogni tick del loop di animazione.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

from avatar_engine.animation.filters import clamp
from avatar_engine.transport.protocol import AvatarStateMessage

# Espressioni facciali standard supportate (compatibili con blendshape ARKit-like,
# usate sia dal viewer Python puro che dal bridge Unity via ZMQ).
STANDARD_EXPRESSIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "surprised",
    "angry",
    "confused",
    "thinking",
)


@dataclass
class AvatarState:
    """Stato corrente (dopo smoothing) dell'avatar, pronto per il rendering."""

    avatar_id: str | None = None
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    head_roll_deg: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    mouth_open: float = 0.0
    blendshapes: dict[str, float] = field(default_factory=lambda: {name: 0.0 for name in STANDARD_EXPRESSIONS})

    _seq_counter: "itertools.count" = field(default_factory=lambda: itertools.count(1), repr=False, compare=False)

    def set_head_pose(
        self,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        *,
        max_yaw: float = 45.0,
        max_pitch: float = 25.0,
        max_roll: float = 15.0,
    ) -> None:
        self.head_yaw_deg = clamp(yaw_deg, -max_yaw, max_yaw)
        self.head_pitch_deg = clamp(pitch_deg, -max_pitch, max_pitch)
        self.head_roll_deg = clamp(roll_deg, -max_roll, max_roll)

    def set_gaze(self, x: float, y: float) -> None:
        self.gaze_x = clamp(x, -1.0, 1.0)
        self.gaze_y = clamp(y, -1.0, 1.0)

    def set_mouth_open(self, amount: float) -> None:
        self.mouth_open = clamp(amount, 0.0, 1.0)

    def set_expression(self, name: str, weight: float) -> None:
        if name not in self.blendshapes and name not in STANDARD_EXPRESSIONS:
            self.blendshapes[name] = 0.0
        self.blendshapes[name] = clamp(weight, 0.0, 1.0)

    def set_expression_exclusive(self, name: str, weight: float = 1.0) -> None:
        """Imposta ``name`` al peso indicato e azzera tutte le altre espressioni standard.

        Utile per passare in modo netto da un'espressione all'altra (es. da "neutral"
        a "happy") senza dover gestire manualmente le altre chiavi.
        """

        for key in list(self.blendshapes.keys()):
            self.blendshapes[key] = 0.0
        self.set_expression(name, weight)

    def reset_pose(self) -> None:
        self.head_yaw_deg = 0.0
        self.head_pitch_deg = 0.0
        self.head_roll_deg = 0.0
        self.gaze_x = 0.0
        self.gaze_y = 0.0

    def to_message(self, timestamp: float | None = None) -> AvatarStateMessage:
        return AvatarStateMessage(
            seq=next(self._seq_counter),
            timestamp=timestamp if timestamp is not None else time.time(),
            avatar_id=self.avatar_id,
            head_yaw_deg=self.head_yaw_deg,
            head_pitch_deg=self.head_pitch_deg,
            head_roll_deg=self.head_roll_deg,
            gaze_x=self.gaze_x,
            gaze_y=self.gaze_y,
            mouth_open=self.mouth_open,
            blendshapes=dict(self.blendshapes),
        )
