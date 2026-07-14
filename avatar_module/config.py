"""Configurazione del modulo avatar (caricabile da YAML)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DisplayConfig:
    """Impostazioni di output video (monitor 40 pollici)."""

    width: int = 1920
    height: int = 1080
    fullscreen: bool = True
    monitor_index: int = 0
    target_fps: int = 30
    window_title: str = "Avatar"
    background_color: tuple = (16, 16, 24)


@dataclass
class GenerationConfig:
    """Generazione dell'avatar da una singola immagine."""

    backend: str = "gagavatar"  # gagavatar | billboard
    gagavatar_repo: str = "third_party/GAGAvatar"
    checkpoint_path: str = "models/gagavatar/GAGAvatar.pt"
    device: str = "cuda"
    image_size: int = 512
    output_dir: str = "data/avatars"


@dataclass
class AnimationConfig:
    """Animazione: tracking della persona, espressioni, idle motion."""

    face_tracking: bool = True
    camera_index: int = 0
    tracking_fps: int = 30
    follow_person: bool = True  # la testa dell'avatar segue l'utente
    eye_tracking: bool = True
    idle_motion: bool = True
    blink_interval_s: float = 4.0
    expression_smoothing: float = 0.35  # 0..1, quota del target applicata per frame
    max_head_yaw_deg: float = 35.0
    max_head_pitch_deg: float = 20.0


@dataclass
class LipSyncConfig:
    """Sincronizzazione labiale."""

    backend: str = "visemes"  # visemes (real-time) | wav2lip (offline)
    sample_rate: int = 16000
    frame_ms: int = 40  # una finestra di analisi ogni 40 ms (25 fps visemi)
    gain: float = 1.6
    wav2lip_checkpoint: str = "models/wav2lip/wav2lip_gan.pth"
    wav2lip_device: str = "cuda"


@dataclass
class CommConfig:
    """Bus ZeroMQ verso l'orchestratore Python."""

    command_bind: str = "tcp://127.0.0.1:5590"  # REP: comandi dall'orchestratore
    event_bind: str = "tcp://127.0.0.1:5591"    # PUB: eventi/stato verso l'esterno
    audio_bind: str = "tcp://127.0.0.1:5592"    # PULL: stream PCM dal TTS
    state_publish_hz: float = 10.0


@dataclass
class AvatarConfig:
    """Configurazione principale del modulo avatar."""

    display: DisplayConfig = field(default_factory=DisplayConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    animation: AnimationConfig = field(default_factory=AnimationConfig)
    lipsync: LipSyncConfig = field(default_factory=LipSyncConfig)
    comm: CommConfig = field(default_factory=CommConfig)
    log_level: str = "INFO"


def _apply_overrides(obj: Any, data: dict) -> None:
    for key, value in data.items():
        if not hasattr(obj, key):
            raise KeyError(f"Chiave di configurazione sconosciuta: {key!r}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _apply_overrides(current, value)
        elif isinstance(current, tuple) and isinstance(value, list):
            setattr(obj, key, tuple(value))
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> AvatarConfig:
    """Carica la configurazione da YAML; senza file restituisce i default."""
    config = AvatarConfig()
    if path is None:
        env_path = os.environ.get("AVATAR_CONFIG")
        path = env_path if env_path else None
    if path is None:
        return config
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File di configurazione non trovato: {path}")
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    _apply_overrides(config, data)
    return config
