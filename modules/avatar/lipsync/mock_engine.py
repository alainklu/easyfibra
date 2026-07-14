"""Lip-sync mock: produce un video placeholder da foto + durata audio."""

from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np

from modules.avatar.config import LipSyncSettings

from .base import LipSyncEngine


class MockLipSyncEngine(LipSyncEngine):
    name = "mock"

    def __init__(self, settings: LipSyncSettings) -> None:
        self.settings = settings

    def sync(self, face_image: str | Path, audio_path: str | Path, output_path: str | Path) -> Path:
        face = Path(face_image)
        audio = Path(audio_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(face))
        if img is None:
            raise FileNotFoundError(face)

        duration = self._audio_duration_seconds(audio)
        fps = 25
        frames = max(1, int(duration * fps))
        h, w = img.shape[:2]
        writer = cv2.VideoWriter(
            str(out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )
        for i in range(frames):
            frame = img.copy()
            # Animazione bocca sinusoidale
            openness = 0.5 + 0.5 * np.sin(i / fps * 8.0)
            cy, cx = int(h * 0.68), w // 2
            cv2.ellipse(
                frame,
                (cx, cy),
                (int(w * 0.12), max(2, int(h * 0.04 * openness))),
                0,
                0,
                360,
                (40, 20, 30),
                -1,
            )
            writer.write(frame)
        writer.release()
        return out

    @staticmethod
    def _audio_duration_seconds(path: Path) -> float:
        if not path.is_file():
            return 1.0
        suffix = path.suffix.lower()
        if suffix == ".wav":
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                return max(0.2, frames / float(rate))
        # Durata stimata per formati non-WAV senza dipendenze extra
        size = path.stat().st_size
        return max(0.5, min(30.0, size / 16000.0))
