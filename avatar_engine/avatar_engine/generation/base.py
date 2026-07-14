"""Interfaccia comune per i backend di generazione dell'avatar 3D a partire da
una singola immagine (foto del cliente presa dalla telecamera).

Ogni backend concreto (mock, GAGAvatar, SplattingAvatar, ...) implementa
``AvatarGeneratorBackend`` e ritorna un ``AvatarAsset`` che descrive dove
si trova il modello generato e come istruire il renderer a caricarlo.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class AvatarAsset:
    """Descrittore del modello 3D generato, indipendente dal backend usato."""

    avatar_id: str
    backend: str
    # Percorso del modello renderizzabile (es. file .ply per Gaussian Splatting,
    # oppure una directory con i pesi 3DMM + splats per GAGAvatar).
    model_path: Path
    source_image_path: Path
    created_at: float = field(default_factory=time.time)
    # Tipo di asset (utile al renderer per scegliere la pipeline di caricamento):
    # "gaussian_splat_ply" | "gagavatar_bundle" | "splatting_avatar_bundle" | "mock"
    asset_type: str = "mock"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model_path"] = str(self.model_path)
        d["source_image_path"] = str(self.source_image_path)
        return d


class GenerationError(RuntimeError):
    """Errore durante la generazione dell'avatar 3D da immagine."""


class AvatarGeneratorBackend(ABC):
    """Backend di generazione avatar 3D one-shot da singola immagine."""

    name: str = "base"

    @abstractmethod
    def generate(self, image_bgr: np.ndarray, *, avatar_id: str | None = None) -> AvatarAsset:
        """Genera un avatar 3D animabile a partire da un'immagine BGR (H, W, 3).

        Deve solllevare :class:`GenerationError` se la generazione fallisce
        (es. nessun volto rilevato nell'immagine, backend non disponibile, ...).
        """

    def generate_from_file(self, image_path: str | Path, *, avatar_id: str | None = None) -> AvatarAsset:
        import cv2

        path = Path(image_path)
        image = cv2.imread(str(path))
        if image is None:
            raise GenerationError(f"impossibile leggere l'immagine: {path}")
        return self.generate(image, avatar_id=avatar_id)

    @staticmethod
    def new_avatar_id() -> str:
        return uuid.uuid4().hex[:12]
