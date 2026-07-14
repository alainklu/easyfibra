from avatar_engine.config import LipsyncConfig
from avatar_engine.lipsync.base import LipsyncError, OfflineLipsyncBackend, RealtimeLipsyncBackend
from avatar_engine.lipsync.viseme_lipsync import RealtimeVisemeLipsync

__all__ = [
    "LipsyncError",
    "RealtimeLipsyncBackend",
    "OfflineLipsyncBackend",
    "RealtimeVisemeLipsync",
    "build_realtime_lipsync_backend",
]


def build_realtime_lipsync_backend(config: LipsyncConfig) -> RealtimeLipsyncBackend:
    if config.backend == "viseme_realtime":
        return RealtimeVisemeLipsync(config)
    if config.backend == "wav2lip":
        raise ValueError(
            "wav2lip e' un backend offline (render_offline), non supporta il lipsync "
            "realtime in streaming: usare 'viseme_realtime' per il dialogo interattivo, "
            "oppure avatar_engine.lipsync.wav2lip_backend.Wav2LipBackend direttamente per "
            "contenuti pre-registrati."
        )
    raise ValueError(f"backend di lipsync non riconosciuto: {config.backend!r}")
