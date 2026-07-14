"""Sincronizzazione labiale (Wav2Lip)."""

from .base import LipSyncEngine
from .factory import create_lipsync_engine

__all__ = ["LipSyncEngine", "create_lipsync_engine"]
