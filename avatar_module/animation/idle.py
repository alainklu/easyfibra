"""Micro-movimenti "idle" per rendere l'avatar vivo anche a riposo.

Combina: battito di ciglia periodico, micro-oscillazioni della testa
(rumore sinusoidale a bassa frequenza) e micro-saccadi dello sguardo.
Tutto deterministico rispetto al tempo, senza dipendenze esterne.
"""

from __future__ import annotations

import math
import random
import time

from avatar_module.state import BlendShapes, GazeTarget, HeadPose


class IdleMotion:
    def __init__(self, blink_interval_s: float = 4.0, seed: int | None = None):
        self._blink_interval = max(1.0, blink_interval_s)
        self._rng = random.Random(seed)
        self._next_blink = time.monotonic() + self._rng.uniform(1.0, self._blink_interval)
        self._blink_started: float | None = None
        self._blink_duration = 0.18
        self._saccade_target = GazeTarget()
        self._next_saccade = time.monotonic()
        self._phase = self._rng.uniform(0.0, math.tau)

    def head_offset(self, now: float | None = None) -> HeadPose:
        """Micro-oscillazione della testa (respiro / peso corporeo)."""
        now = time.monotonic() if now is None else now
        t = now + self._phase
        return HeadPose(
            yaw=1.6 * math.sin(t * 0.31) + 0.5 * math.sin(t * 0.83),
            pitch=1.1 * math.sin(t * 0.47) + 0.4 * math.sin(t * 1.13),
            roll=0.6 * math.sin(t * 0.23),
        )

    def gaze_offset(self, now: float | None = None) -> GazeTarget:
        """Micro-saccadi: piccoli spostamenti casuali dello sguardo."""
        now = time.monotonic() if now is None else now
        if now >= self._next_saccade:
            self._saccade_target = GazeTarget(
                x=self._rng.uniform(-0.08, 0.08),
                y=self._rng.uniform(-0.05, 0.05),
            )
            self._next_saccade = now + self._rng.uniform(0.8, 2.5)
        return self._saccade_target

    def blink_weight(self, now: float | None = None) -> float:
        """Peso di eyeBlink in [0,1]: 0 aperto, 1 chiuso. Profilo triangolare."""
        now = time.monotonic() if now is None else now
        if self._blink_started is None:
            if now >= self._next_blink:
                self._blink_started = now
            else:
                return 0.0
        progress = (now - self._blink_started) / self._blink_duration
        if progress >= 1.0:
            self._blink_started = None
            self._next_blink = now + self._rng.uniform(
                self._blink_interval * 0.5, self._blink_interval * 1.5
            )
            return 0.0
        # Salita rapida, discesa piu lenta.
        return 1.0 - abs(progress * 2.0 - 1.0)

    def apply(self, blendshapes: BlendShapes, now: float | None = None) -> None:
        weight = self.blink_weight(now)
        if weight > 0.0:
            blendshapes.set("eyeBlinkLeft", max(blendshapes.get("eyeBlinkLeft", 0.0), weight))
            blendshapes.set("eyeBlinkRight", max(blendshapes.get("eyeBlinkRight", 0.0), weight))
