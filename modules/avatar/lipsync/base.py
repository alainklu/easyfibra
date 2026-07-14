"""Interfaccia lip-sync."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class LipSyncEngine(ABC):
    name: str = "base"

    @abstractmethod
    def sync(self, face_image: str | Path, audio_path: str | Path, output_path: str | Path) -> Path:
        """Genera video con labbra sincronizzate all'audio TTS."""
