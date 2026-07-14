"""Modulo avatar 3D per umanoide interattivo.

Stack open-source:
- Ricostruzione one-shot: GAGAvatar (3D Gaussian Splatting)
- Lip-sync: Wav2Lip (lipsync / wyn-wav2lip)
- IPC: ZeroMQ verso l'orchestratore Python
- Tracking: FLAME/MediaPipe (espressione + sguardo)
"""

from .config import AvatarConfig, load_config
from .service import AvatarService

__all__ = ["AvatarConfig", "load_config", "AvatarService"]
__version__ = "0.1.0"
