"""Interfaccia comune per i backend di sincronizzazione labiale.

Due modalita' complementari sono supportate dal modulo avatar:

- **Realtime (streaming)**: guida l'apertura della bocca dell'avatar 3D
  (parametro ``mouth_open`` in ``AvatarState``) frame per frame man mano che
  l'audio del TTS viene sintetizzato/riprodotto. E' l'unica modalita'
  adeguata per un'interazione conversazionale a bassa latenza con un avatar
  3D Gaussian Splatting animato via blendshape/3DMM.
- **Offline (batch)**: dato un file audio completo e un video/immagine
  sorgente, genera un video con le labbra sincronizzate (tipicamente Wav2Lip).
  Utile per contenuti pre-registrati (es. video di benvenuto), non per il
  dialogo interattivo in tempo reale.

Un backend puo' implementare una, l'altra o entrambe le modalita'.
"""

from __future__ import annotations

from abc import ABC
from pathlib import Path

import numpy as np


class LipsyncError(RuntimeError):
    """Errore durante la sincronizzazione labiale."""


class RealtimeLipsyncBackend(ABC):
    """Backend di lipsync realtime: consuma chunk audio e produce apertura bocca."""

    def process_chunk(self, samples: np.ndarray, timestamp: float | None = None) -> float:
        """Ritorna l'apertura bocca in [0, 1] per il chunk audio fornito."""

        raise NotImplementedError

    def reset(self) -> None:
        pass


class OfflineLipsyncBackend(ABC):
    """Backend di lipsync offline: genera un video con le labbra sincronizzate."""

    def render_offline(
        self, *, face_source: str | Path, audio_path: str | Path, output_path: str | Path
    ) -> Path:
        """Genera un video con lipsync e ritorna il percorso del file prodotto."""

        raise NotImplementedError
