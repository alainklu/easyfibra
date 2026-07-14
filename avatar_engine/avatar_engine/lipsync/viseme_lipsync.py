"""Lipsync realtime basato sull'energia del segnale audio (fallback "viseme").

Approccio: la sintesi vocale (TTS) del sistema emette l'audio a chunk mentre
viene riprodotto; per ciascun chunk calcoliamo l'ampiezza RMS del segnale e la
mappiamo (con guadagno configurabile + filtro One-Euro per evitare scatti) su
un valore di apertura bocca in [0, 1] applicato in tempo reale all'avatar.

Questo NON e' un lipsync fonetico accurato (non distingue le viseme per
fonema, es. "o" vs "m"): e' pero' l'unica strategia realmente a bassa latenza
compatibile con audio TTS *in streaming*, dato che modelli come Wav2Lip
lavorano offline su una clip audio/video completa e non sono pensati per il
dialogo interattivo. Per contenuti pre-registrati dove la latenza non e' un
vincolo, usare invece :class:`avatar_engine.lipsync.wav2lip_backend.Wav2LipBackend`.
"""

from __future__ import annotations

import numpy as np

from avatar_engine.animation.filters import OneEuroFilter, clamp
from avatar_engine.config import LipsyncConfig
from avatar_engine.lipsync.base import RealtimeLipsyncBackend


class RealtimeVisemeLipsync(RealtimeLipsyncBackend):
    name = "viseme_realtime"

    def __init__(self, config: LipsyncConfig | None = None) -> None:
        self.config = config or LipsyncConfig()
        # min_cutoff/beta piu' alti dei filtri di pose: la bocca deve reagire
        # rapidamente all'audio, un lag anche piccolo si nota molto sul lipsync.
        self._smoother = OneEuroFilter(min_cutoff=3.0, beta=0.7, d_cutoff=1.0)
        self._elapsed_s = 0.0
        # Sotto questa soglia RMS consideriamo il chunk "silenzio" (bocca chiusa),
        # per evitare micro-movimenti dovuti al solo rumore di fondo.
        self.silence_rms_threshold = 0.01

    def process_chunk(self, samples: np.ndarray, timestamp: float | None = None) -> float:
        if samples is None or samples.size == 0:
            return self._advance_and_filter(0.0, timestamp)

        samples = np.asarray(samples, dtype=np.float32)
        # Normalizza se il chunk e' in formato intero (es. int16 da un device audio).
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 1.5:
            samples = samples / 32768.0

        rms = float(np.sqrt(np.mean(np.square(samples))))
        if rms < self.silence_rms_threshold:
            raw = 0.0
        else:
            raw = clamp(rms * self.config.gain, 0.0, 1.0)

        return self._advance_and_filter(raw, timestamp)

    def _advance_and_filter(self, raw_value: float, timestamp: float | None) -> float:
        if timestamp is None:
            timestamp = self._elapsed_s
            self._elapsed_s += self.config.frame_ms / 1000.0
        return clamp(self._smoother.filter(raw_value, timestamp), 0.0, 1.0)

    def reset(self) -> None:
        self._smoother.reset()
        self._elapsed_s = 0.0
