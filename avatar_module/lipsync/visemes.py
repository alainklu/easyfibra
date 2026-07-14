"""Lip-sync in tempo reale: da PCM del TTS a blendshape della bocca.

Wav2Lip lavora offline su video completi (audio + video -> video), quindi non
e adatto al loop real-time di un avatar 3D che riceve lo stream PCM dal TTS
mentre parla. Questo modulo copre il caso real-time con un approccio classico
e leggero (nessuna GPU richiesta):

- energia RMS della finestra  -> apertura della mascella (jawOpen)
- centroide spettrale         -> vocali chiuse/arrotondate (mouthFunnel/Pucker)
                                 vs vocali aperte/distese (mouthStretch)
- rapporto alte frequenze     -> consonanti fricative (labbra tese)

Latenza: una finestra (default 40 ms), adatta a monitor a 30 fps.
Per il rendering video offline di massima qualita resta disponibile
`Wav2LipRunner` in avatar_module/lipsync/wav2lip.py.
"""

from __future__ import annotations

import numpy as np


class VisemeMapper:
    def __init__(self, sample_rate: int = 16000, frame_ms: int = 40, gain: float = 1.6):
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.gain = gain
        self._noise_floor = 1e-4
        self._peak = 0.02  # si adatta dinamicamente al volume del TTS
        self._previous_open = 0.0

    def process(self, pcm: np.ndarray) -> dict[str, float]:
        """Converte una finestra PCM float32 mono [-1,1] in pesi blendshape."""
        if pcm.dtype == np.int16:
            pcm = pcm.astype(np.float32) / 32768.0
        pcm = np.asarray(pcm, dtype=np.float32).flatten()
        if pcm.size == 0:
            return self.silence()

        rms = float(np.sqrt(np.mean(pcm**2)))
        self._peak = max(self._peak * 0.999, rms)  # decadimento lento del picco
        if rms <= self._noise_floor:
            return self.silence()

        # Apertura bocca dall'energia, normalizzata sul picco recente.
        openness = min(1.0, (rms / self._peak) * self.gain)
        # Attack veloce, release morbido: evita "sfarfallio" della mascella.
        if openness > self._previous_open:
            openness = 0.6 * openness + 0.4 * self._previous_open
        else:
            openness = 0.3 * openness + 0.7 * self._previous_open
        self._previous_open = openness

        spectrum = np.abs(np.fft.rfft(pcm * np.hanning(pcm.size)))
        freqs = np.fft.rfftfreq(pcm.size, d=1.0 / self.sample_rate)
        total = float(spectrum.sum()) + 1e-9
        centroid = float((spectrum * freqs).sum()) / total
        high_ratio = float(spectrum[freqs > 3500].sum()) / total

        shapes: dict[str, float] = {"jawOpen": round(openness * 0.85, 4)}
        if high_ratio > 0.35:
            # Fricative/sibilanti (s, f, sh): bocca quasi chiusa, labbra tese.
            shapes["jawOpen"] = round(openness * 0.25, 4)
            shapes["mouthStretchLeft"] = round(min(1.0, openness * 0.7), 4)
            shapes["mouthStretchRight"] = round(min(1.0, openness * 0.7), 4)
        elif centroid < 700:
            # Vocali arrotondate (o, u): labbra a imbuto.
            shapes["mouthFunnel"] = round(min(1.0, openness * 0.8), 4)
            shapes["mouthPucker"] = round(min(1.0, openness * 0.5), 4)
        elif centroid > 1800:
            # Vocali distese (i, e): angoli della bocca allargati.
            shapes["mouthStretchLeft"] = round(min(1.0, openness * 0.5), 4)
            shapes["mouthStretchRight"] = round(min(1.0, openness * 0.5), 4)
        return shapes

    def silence(self) -> dict[str, float]:
        self._previous_open *= 0.6
        if self._previous_open < 0.02:
            self._previous_open = 0.0
            return {}
        return {"jawOpen": round(self._previous_open * 0.85, 4)}

    def is_speech(self, shapes: dict[str, float]) -> bool:
        return shapes.get("jawOpen", 0.0) > 0.02 or len(shapes) > 1
