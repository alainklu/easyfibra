"""Factory backend avatar."""

from __future__ import annotations

from modules.avatar.config import AvatarConfig

from .base import AvatarBackend
from .gagavatar import GAGAvatarBackend
from .mock import MockAvatarBackend


def create_backend(config: AvatarConfig) -> AvatarBackend:
    name = (config.backend or "mock").lower().strip()
    if name == "gagavatar":
        return GAGAvatarBackend(config)
    if name == "mock":
        return MockAvatarBackend(config)
    raise ValueError(
        f"Backend avatar sconosciuto: {name!r}. Usa 'mock' o 'gagavatar'."
    )
