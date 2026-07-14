"""Offline Piper TTS and Rhubarb timing integration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from .models import SpeechResponse
from .visemes import approximate_italian_visemes, rhubarb_cues_to_visemes


class PiperSpeechService:
    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def speak(self, text: str, voice: str) -> SpeechResponse:
        piper_bin = os.getenv("PIPER_BIN", "piper")
        model = os.getenv("PIPER_MODEL")
        if not model or not shutil.which(piper_bin):
            raise HTTPException(
                503,
                "Piper non configurato. Imposta PIPER_BIN e PIPER_MODEL per il TTS locale.",
            )

        audio_id = str(uuid4())
        wav_path = self.storage_dir / f"{audio_id}.wav"
        try:
            subprocess.run(
                [piper_bin, "--model", model, "--output_file", str(wav_path)],
                input=text,
                text=True,
                check=True,
                capture_output=True,
                timeout=60,
            )
            with wave.open(str(wav_path), "rb") as wav:
                duration_ms = round(wav.getnframes() / wav.getframerate() * 1000)
        except (OSError, subprocess.SubprocessError, wave.Error) as error:
            wav_path.unlink(missing_ok=True)
            raise HTTPException(502, f"Generazione TTS non riuscita: {error}") from error

        return SpeechResponse(
            audio_url=f"/assets/{wav_path.name}",
            duration_ms=duration_ms,
            visemes=self._align(wav_path, text),
        )

    def _align(self, wav_path: Path, text: str):
        rhubarb = os.getenv("RHUBARB_BIN", "rhubarb")
        if shutil.which(rhubarb):
            try:
                completed = subprocess.run(
                    [rhubarb, "-f", "json", "-d", "it", str(wav_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                return rhubarb_cues_to_visemes(json.loads(completed.stdout)["mouthCues"])
            except (json.JSONDecodeError, subprocess.SubprocessError):
                pass
        return approximate_italian_visemes(text)
