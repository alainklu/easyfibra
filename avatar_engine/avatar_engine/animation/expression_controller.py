"""Controller delle espressioni facciali: gestisce transizioni fluide (easing)
tra i pesi delle blendshape invece di applicarle a scatti.

Espone un'API pensata per essere chiamata direttamente dall'orchestratore
(es. in risposta a un evento del dialogo: "l'utente ha detto una battuta"
-> ``set_expression('happy')``) oppure dal modulo TTS/NLG per esprimere
il tono della frase pronunciata.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from avatar_engine.animation.filters import clamp
from avatar_engine.animation.state import STANDARD_EXPRESSIONS


def _smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class _Transition:
    start_weight: float
    target_weight: float
    start_time: float
    duration: float


class ExpressionController:
    """Interpola nel tempo i pesi delle espressioni facciali dell'avatar."""

    def __init__(self, default_transition_seconds: float = 0.35) -> None:
        self.default_transition_seconds = default_transition_seconds
        self._current: dict[str, float] = {name: 0.0 for name in STANDARD_EXPRESSIONS}
        self._current["neutral"] = 1.0
        self._transitions: dict[str, _Transition] = {}

    def set_expression(
        self,
        name: str,
        weight: float = 1.0,
        *,
        exclusive: bool = True,
        duration: float | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Imposta il peso target di ``name``, con transizione fluida.

        Se ``exclusive`` e' True (default), tutte le altre espressioni note
        vengono portate a 0, per ottenere un cambio espressione "netto".
        """

        timestamp = timestamp if timestamp is not None else time.time()
        duration = duration if duration is not None else self.default_transition_seconds
        weight = clamp(weight, 0.0, 1.0)

        if name not in self._current:
            self._current[name] = 0.0

        targets = {name: weight}
        if exclusive:
            for other in self._current:
                if other != name:
                    targets[other] = 0.0

        for key, target_weight in targets.items():
            current_weight = self._current.get(key, 0.0)
            if key in self._transitions:
                current_weight = self._transitions[key].start_weight + (
                    self._transitions[key].target_weight - self._transitions[key].start_weight
                ) * _smoothstep(
                    (timestamp - self._transitions[key].start_time) / max(self._transitions[key].duration, 1e-6)
                )
            self._transitions[key] = _Transition(
                start_weight=current_weight, target_weight=target_weight, start_time=timestamp, duration=duration
            )

    def update(self, timestamp: float | None = None) -> dict[str, float]:
        """Avanza le transizioni in corso e ritorna i pesi correnti delle blendshape."""

        timestamp = timestamp if timestamp is not None else time.time()
        finished: list[str] = []
        for key, transition in self._transitions.items():
            t = (timestamp - transition.start_time) / max(transition.duration, 1e-6)
            eased = _smoothstep(t)
            self._current[key] = transition.start_weight + (transition.target_weight - transition.start_weight) * eased
            if t >= 1.0:
                finished.append(key)
        for key in finished:
            del self._transitions[key]
        return dict(self._current)

    @property
    def current(self) -> dict[str, float]:
        return dict(self._current)
