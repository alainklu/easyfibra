"""Modulo TTS con pubblicazione audio su bus ZeroMQ per lip-sync."""

from __future__ import annotations

import logging
import tempfile
import time
import wave
from pathlib import Path

from orchestrator.config import SystemConfig, TtsModuleConfig, load_config
from orchestrator.message_bus import Message, MessageBus
from orchestrator.protocol import MessageType, TtsAudioPayload

logger = logging.getLogger(__name__)


class TtsModule:
    """
    Modulo Text-to-Speech open-source.

    Engine default: pyttsx3 (offline, open-source).
    Pubblica TTS_AUDIO sul bus per sincronizzazione labiale Wav2Lip.
    """

    def __init__(self, config: SystemConfig | None = None):
        self.config = config or load_config()
        self._tts_cfg: TtsModuleConfig = self.config.modules.tts
        self._bus = MessageBus(self.config.orchestrator.event_bus_endpoint, bind=False)
        self._engine = None

    def start(self) -> None:
        self._bus.start()
        self._init_engine()
        logger.info("TtsModule avviato (engine=%s)", self._tts_cfg.engine)

    def stop(self) -> None:
        self._bus.stop()

    def _init_engine(self) -> None:
        if self._tts_cfg.engine == "pyttsx3":
            try:
                import pyttsx3

                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", 150)
            except ImportError:
                logger.warning("pyttsx3 non installato. pip install humanoid-avatar[tts]")
        else:
            logger.warning("Engine TTS '%s' non implementato, uso pyttsx3", self._tts_cfg.engine)

    def speak(self, text: str, save_path: str | None = None) -> str:
        """
        Sintetizza testo e pubblica audio per lip-sync.

        Returns:
            Path del file audio WAV generato
        """
        audio_dir = Path(self.config.paths.audio_dir)
        audio_dir.mkdir(parents=True, exist_ok=True)

        if save_path is None:
            save_path = str(audio_dir / f"tts_{int(time.time())}.wav")

        self._bus.publish(
            Message.create(MessageType.TTS_START, {"text": text}, source="tts")
        )

        if self._engine:
            self._engine.save_to_file(text, save_path)
            self._engine.runAndWait()
        else:
            self._generate_silent_wav(save_path, duration_sec=len(text) * 0.05)

        duration_ms = self._get_wav_duration(save_path)
        payload = TtsAudioPayload(
            audio_path=save_path,
            text=text,
            sample_rate=22050,
            duration_ms=duration_ms,
        )

        self._bus.publish(
            Message.create(MessageType.TTS_AUDIO, payload.model_dump(), source="tts")
        )
        self._bus.publish(
            Message.create(MessageType.TTS_END, {"text": text, "audio_path": save_path}, source="tts")
        )

        logger.info("TTS completato: '%s' → %s", text[:50], save_path)
        return save_path

    def _generate_silent_wav(self, path: str, duration_sec: float = 1.0, sr: int = 22050) -> None:
        n_samples = int(sr * duration_sec)
        with wave.open(path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * n_samples)

    def _get_wav_duration(self, path: str) -> float:
        try:
            with wave.open(path, "r") as wf:
                return wf.getnframes() / wf.getframerate() * 1000
        except Exception:
            return 0.0


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Modulo TTS")
    parser.add_argument("text", help="Testo da sintetizzare")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    module = TtsModule()
    module.start()
    module.speak(args.text)
    module.stop()


if __name__ == "__main__":
    main()
