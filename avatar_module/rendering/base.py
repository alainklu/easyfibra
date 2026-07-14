"""Interfaccia dei renderer e factory in base al backend dell'avatar."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from avatar_module.generation.generator import GeneratedAvatar
from avatar_module.state import AvatarState

logger = logging.getLogger(__name__)


class Renderer(ABC):
    """Trasforma un `AvatarState` in un frame BGR (numpy HxWx3 uint8)."""

    @abstractmethod
    def load(self, avatar: GeneratedAvatar) -> None:
        """Carica il bundle dell'avatar (chiamato una volta, o al cambio cliente)."""

    @abstractmethod
    def render(self, state: AvatarState) -> np.ndarray:
        """Renderizza un frame dallo stato corrente."""

    def close(self) -> None:
        pass


def create_renderer(avatar: GeneratedAvatar, config) -> Renderer:
    """Sceglie il renderer: GAGAvatar (3DGS) se disponibile, altrimenti billboard."""
    if avatar.backend == "gagavatar" and avatar.features_file is not None:
        try:
            from avatar_module.rendering.gaussian import GaussianRenderer

            renderer = GaussianRenderer(config)
            renderer.load(avatar)
            return renderer
        except Exception as exc:
            logger.warning(
                "Renderer Gaussian non disponibile (%s): fallback billboard", exc
            )
    from avatar_module.rendering.billboard import BillboardRenderer

    renderer = BillboardRenderer(config)
    renderer.load(avatar)
    return renderer
