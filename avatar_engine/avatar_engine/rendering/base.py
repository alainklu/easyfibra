"""Interfaccia comune per i backend di rendering dell'avatar.

Due implementazioni sono fornite:

- :class:`avatar_engine.rendering.unity_bridge.UnityZmqRenderer`: pubblica
  stato/comandi sul bus ZeroMQ per un renderer Unity esterno (plugin C# lato
  Unity, non incluso in questo modulo Python - vedi docs/ARCHITECTURE.md).
- :class:`avatar_engine.rendering.gaussian_splat_renderer.PythonGaussianSplatRenderer`:
  renderer Python puro, senza Unity, per sistemi che vogliono restare
  interamente nello stack Python.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from avatar_engine.generation.base import AvatarAsset
from avatar_engine.transport.protocol import AvatarStateMessage, EventMessage


class RendererBackend(ABC):
    name: str = "base"

    @abstractmethod
    def load_avatar(self, asset: AvatarAsset) -> None:
        """Istruisce il renderer a caricare l'avatar descritto da ``asset``."""

    @abstractmethod
    def push_state(self, state_message: AvatarStateMessage) -> None:
        """Invia il frame di stato corrente (pose/gaze/blendshape/mouth) al renderer."""

    def poll_events(self) -> EventMessage | None:
        """Ritorna il prossimo evento/telemetria dal renderer, se disponibile."""

        return None

    def close(self) -> None:
        pass

    def __enter__(self) -> "RendererBackend":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
