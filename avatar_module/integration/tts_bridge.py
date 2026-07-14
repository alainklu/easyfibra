"""Bridge tra il TTS del sistema e il modulo avatar.

Qualsiasi TTS che produca PCM (Piper, Coqui TTS, espeak-ng, ...) puo essere
collegato: basta fornire una funzione che, dato il testo, produca chunk PCM.

Con Piper (open-source, MIT, ottima qualita in italiano):

    from avatar_module.integration import AvatarClient, TTSBridge

    bridge = TTSBridge(AvatarClient())
    bridge.say_with_piper("Benvenuto in negozio!", model="it_IT-riccardo-x_low")

Con un TTS generico a stream:

    bridge.say_streaming(tts.stream(text), sample_rate=22050)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Iterable

import numpy as np

from avatar_module.integration.client import AvatarClient

logger = logging.getLogger(__name__)

_CHUNK_SAMPLES = 1024


class TTSBridge:
    def __init__(self, client: AvatarClient, play_audio: bool = True):
        self._client = client
        self._play_audio = play_audio

    def say_streaming(
        self, chunks: Iterable[bytes | np.ndarray], sample_rate: int
    ) -> None:
        """Invia uno stream PCM al lip-sync (e opzionalmente agli speaker)."""
        player = _AudioPlayer(sample_rate) if self._play_audio else None
        self._client.speak_start(sample_rate=sample_rate)
        try:
            for chunk in chunks:
                self._client.send_audio(chunk, sample_rate=sample_rate)
                if player is not None:
                    player.play(chunk)
        finally:
            self._client.send_audio(b"", sample_rate=sample_rate, final=True)
            if player is not None:
                player.close()

    def say_wav(self, wav_path: str | Path) -> None:
        """Riproduce un file WAV sincronizzando le labbra."""
        with wave.open(str(wav_path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()

            def chunks():
                while True:
                    data = wav.readframes(_CHUNK_SAMPLES)
                    if not data:
                        break
                    pcm = np.frombuffer(data, dtype=np.int16)
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
                    yield pcm

            self.say_streaming(chunks(), sample_rate=sample_rate)

    def say_with_piper(
        self,
        text: str,
        model: str = "it_IT-riccardo-x_low",
        piper_bin: str = "piper",
    ) -> None:
        """Sintetizza con Piper TTS e riproduce con lip-sync.

        Piper emette PCM int16 raw su stdout con --output-raw; il sample rate
        dipende dal modello (22050 Hz per i modelli x_low/medium).
        """
        if shutil.which(piper_bin) is None:
            raise FileNotFoundError(
                f"Eseguibile {piper_bin!r} non trovato. Installare Piper TTS: "
                "https://github.com/rhasspy/piper"
            )
        process = subprocess.Popen(
            [piper_bin, "--model", model, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        process.stdin.write(text.encode("utf-8"))
        process.stdin.close()

        def chunks():
            while True:
                data = process.stdout.read(_CHUNK_SAMPLES * 2)
                if not data:
                    break
                yield np.frombuffer(data, dtype=np.int16)

        try:
            self.say_streaming(chunks(), sample_rate=22050)
        finally:
            process.wait(timeout=10)


class _AudioPlayer:
    """Riproduzione locale via sounddevice; no-op se non installato."""

    def __init__(self, sample_rate: int):
        self._stream = None
        try:
            import sounddevice

            self._stream = sounddevice.RawOutputStream(
                samplerate=sample_rate, channels=1, dtype="int16"
            )
            self._stream.start()
        except Exception as exc:
            logger.warning("Riproduzione audio non disponibile: %s", exc)

    def play(self, chunk: bytes | np.ndarray) -> None:
        if self._stream is None:
            return
        if isinstance(chunk, np.ndarray):
            chunk = chunk.astype(np.int16).tobytes()
        self._stream.write(chunk)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
