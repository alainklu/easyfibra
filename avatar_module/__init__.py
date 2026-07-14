"""Modulo avatar 3D per umanoide interattivo.

Architettura 100% open-source:
- Generazione one-shot da singola immagine (GAGAvatar, 3D Gaussian Splatting)
- Animazione real-time di espressioni, testa e sguardo (MediaPipe + FLAME/ARKit)
- Lip-sync in tempo reale (visemi da audio) e offline (Wav2Lip)
- Comunicazione con l'orchestratore via ZeroMQ
"""

__version__ = "0.1.0"

from avatar_module.config import AvatarConfig, load_config
from avatar_module.state import AvatarState, BlendShapes, GazeTarget, HeadPose

__all__ = [
    "AvatarConfig",
    "load_config",
    "AvatarState",
    "BlendShapes",
    "HeadPose",
    "GazeTarget",
]
