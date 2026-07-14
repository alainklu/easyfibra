"""Factory motori lip-sync."""

from __future__ import annotations

from modules.avatar.config import LipSyncSettings

from .base import LipSyncEngine
from .mock_engine import MockLipSyncEngine
from .wav2lip_engine import Wav2LipEngine


def create_lipsync_engine(settings: LipSyncSettings) -> LipSyncEngine:
    if not settings.enabled:
        return MockLipSyncEngine(settings)
    backend = (settings.backend or "mock").lower()
    if backend == "mock":
        return MockLipSyncEngine(settings)
    if backend in {"lipsync", "wav2lip", "wyn_wav2lip"}:
        return Wav2LipEngine(settings)
    raise ValueError(f"Backend lip-sync sconosciuto: {backend!r}")
