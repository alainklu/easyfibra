"""Interfaccia astratta del backend avatar 3D."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from modules.avatar.protocol import ExpressionState, GazeState


@dataclass
class RenderFrame:
    """Frame BGR uint8 pronto per display OpenCV / kiosk."""

    image: np.ndarray
    fps_hint: float = 30.0
    meta: dict[str, Any] = field(default_factory=dict)


class AvatarBackend(ABC):
    """Contratto implementato da mock e GAGAvatar."""

    name: str = "base"

    @abstractmethod
    def create_from_photo(self, photo_path: str, identity_id: str) -> dict[str, Any]:
        """Ricostruisce avatar one-shot da singola foto."""

    @abstractmethod
    def load_identity(self, identity_id: str) -> dict[str, Any]:
        """Carica avatar già materializzato."""

    @abstractmethod
    def set_expression(self, expression: ExpressionState) -> None:
        ...

    @abstractmethod
    def set_gaze(self, gaze: GazeState) -> None:
        ...

    @abstractmethod
    def drive_from_image(self, driver_image_path: str) -> None:
        """Reenactment da frame camera (tracking FLAME)."""

    @abstractmethod
    def render(self) -> RenderFrame:
        """Produce il frame corrente."""

    def begin_speech(self, audio_path: str) -> None:
        """Hook opzionale prima del lip-sync."""

    def end_speech(self) -> None:
        """Ritorno a idle dopo TTS."""

    def close(self) -> None:
        """Rilascio risorse GPU/file."""
