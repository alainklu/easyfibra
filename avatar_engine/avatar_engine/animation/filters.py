"""Filtri di smoothing per segnali di tracking rumorosi (head-pose, gaze).

Implementa il filtro "One Euro" (Casiez, Roussel, Vogel 2012), lo standard
de-facto per il filtraggio a bassa latenza di input interattivi: riduce il
jitter a basse velocita' di variazione del segnale, ma rimane reattivo
(poco lag) quando il segnale cambia rapidamente.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _low_pass(prev: float | None, value: float, alpha: float) -> float:
    if prev is None:
        return value
    return alpha * value + (1.0 - alpha) * prev


def _alpha(cutoff_hz: float, dt: float) -> float:
    if dt <= 0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-9))
    return 1.0 / (1.0 + tau / dt)


@dataclass
class OneEuroFilter:
    """Filtro One-Euro monodimensionale.

    Parameters
    ----------
    min_cutoff:
        Frequenza di taglio minima (Hz). Valori piu' bassi = piu' smoothing
        a riposo, ma piu' lag sui movimenti lenti.
    beta:
        Coefficiente di adattamento alla velocita'. Valori piu' alti rendono
        il filtro piu' reattivo sui movimenti rapidi (meno lag), a scapito
        di un po' di jitter residuo.
    d_cutoff:
        Frequenza di taglio per il filtraggio della derivata (velocita').
    """

    min_cutoff: float = 1.0
    beta: float = 0.3
    d_cutoff: float = 1.0

    def __post_init__(self) -> None:
        self._prev_value: float | None = None
        self._prev_deriv: float = 0.0
        self._prev_time: float | None = None

    def reset(self) -> None:
        self._prev_value = None
        self._prev_deriv = 0.0
        self._prev_time = None

    def filter(self, value: float, timestamp: float) -> float:
        """Filtra ``value`` osservato al tempo ``timestamp`` (secondi)."""

        if self._prev_time is None:
            dt = 1.0 / 60.0
        else:
            dt = timestamp - self._prev_time
            if dt <= 0:
                dt = 1e-6

        prev_value = self._prev_value if self._prev_value is not None else value
        deriv_raw = (value - prev_value) / dt
        a_d = _alpha(self.d_cutoff, dt)
        deriv_filtered = _low_pass(self._prev_deriv, deriv_raw, a_d)

        cutoff = self.min_cutoff + self.beta * abs(deriv_filtered)
        a = _alpha(cutoff, dt)
        value_filtered = _low_pass(self._prev_value, value, a)

        self._prev_value = value_filtered
        self._prev_deriv = deriv_filtered
        self._prev_time = timestamp
        return value_filtered


class OneEuroFilter2D:
    """Coppia di filtri One-Euro indipendenti per segnali 2D (es. gaze x/y)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3, d_cutoff: float = 1.0):
        self.x = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.y = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return self.x.filter(x, timestamp), self.y.filter(y, timestamp)

    def reset(self) -> None:
        self.x.reset()
        self.y.reset()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
