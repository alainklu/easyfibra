"""Sincronizzazione labiale audio-video con Wav2Lip."""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from orchestrator.config import LipSyncConfig

logger = logging.getLogger(__name__)


class LipSyncEngine:
    """
    Integrazione Wav2Lip per sincronizzazione labiale con TTS.

    Supporta il pacchetto open-source `wyn-wav2lip` con quality settings:
    Fast, Improved, Enhanced.
    """

    QUALITY_MAP = {
        "fast": "fast",
        "improved": "improved",
        "enhanced": "enhanced",
    }

    def __init__(self, config: LipSyncConfig | None = None):
        config = config or LipSyncConfig()
        self.config = config
        self._wav2lip_available = self._check_wav2lip()

    @property
    def is_available(self) -> bool:
        return self._wav2lip_available

    def _check_wav2lip(self) -> bool:
        if self.config.engine == "none":
            return False
        try:
            import importlib

            importlib.import_module("wyn_wav2lip")
            return True
        except ImportError:
            try:
                import lipsync  # noqa: F401
                return True
            except ImportError:
                logger.info(
                    "Wav2Lip non installato. Installare con: pip install humanoid-avatar[lip-sync]"
                )
                return False

    def sync(
        self,
        face_frame: np.ndarray,
        audio_path: str,
        output_path: str | None = None,
    ) -> np.ndarray | str | None:
        """
        Sincronizza labbra del frame avatar con audio TTS.

        Args:
            face_frame: Frame BGR del volto avatar
            audio_path: Path file audio WAV dal modulo TTS
            output_path: Path output video (opzionale)

        Returns:
            Frame BGR con labbra sincronizzate, o path video se output_path specificato
        """
        if not self._wav2lip_available:
            return self._fallback_mouth_animation(face_frame, audio_path)

        quality = self.QUALITY_MAP.get(self.config.quality, "improved")

        try:
            return self._sync_wyn_wav2lip(face_frame, audio_path, output_path, quality)
        except Exception as exc:
            logger.error("Wav2Lip sync failed: %s", exc)
            return self._fallback_mouth_animation(face_frame, audio_path)

    def _sync_wyn_wav2lip(
        self,
        face_frame: np.ndarray,
        audio_path: str,
        output_path: str | None,
        quality: str,
    ) -> np.ndarray | str | None:
        """Sincronizzazione via wyn-wav2lip."""
        with tempfile.TemporaryDirectory() as tmpdir:
            face_path = Path(tmpdir) / "face.jpg"
            cv2.imwrite(str(face_path), face_frame)
            out_video = output_path or str(Path(tmpdir) / "synced.mp4")

            cmd = [
                sys.executable, "-m", "wyn_wav2lip",
                "--face", str(face_path),
                "--audio", audio_path,
                "--outfile", out_video,
                "--quality", quality,
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.decode())

            if output_path:
                return output_path

            cap = cv2.VideoCapture(out_video)
            ret, frame = cap.read()
            cap.release()
            return frame if ret else None

    def _fallback_mouth_animation(
        self, face_frame: np.ndarray, audio_path: str
    ) -> np.ndarray:
        """
        Animazione labiale semplificata basata sull'energia audio.
        Fallback quando Wav2Lip non è disponibile.
        """
        try:
            audio, sr = sf.read(audio_path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            rms = np.sqrt(np.mean(audio**2))
            mouth_open = min(1.0, rms * 10.0)
        except Exception:
            mouth_open = 0.3

        frame = face_frame.copy()
        h, w = frame.shape[:2]
        cx, cy = w // 2, int(h * 0.72)
        mouth_w = int(w * 0.08 * (1 + mouth_open))
        mouth_h = int(h * 0.02 * (1 + mouth_open * 2))
        cv2.ellipse(frame, (cx, cy), (mouth_w, mouth_h), 0, 0, 360, (40, 30, 30), -1)
        return frame

    def get_audio_energy_envelope(self, audio_path: str, fps: int = 25) -> list[float]:
        """Calcola envelope energia audio per driving labiale frame-by-frame."""
        audio, sr = sf.read(audio_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        samples_per_frame = sr // fps
        envelope = []
        for i in range(0, len(audio), samples_per_frame):
            chunk = audio[i : i + samples_per_frame]
            rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) > 0 else 0.0
            envelope.append(min(1.0, rms * 10.0))
        return envelope
