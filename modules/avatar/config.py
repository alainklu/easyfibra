"""Caricamento configurazione modulo avatar."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GAGAvatarSettings:
    repo_path: str = "/opt/GAGAvatar"
    checkpoint: str = "/opt/GAGAvatar/assets/GAGAvatar.pt"
    track_repo_path: str = "/opt/GAGAvatar_track"
    device: str = "cuda"
    image_size: int = 512


@dataclass
class LipSyncSettings:
    enabled: bool = True
    backend: str = "mock"
    quality: str = "Fast"
    device: str = "cuda"
    checkpoint: str = "weights/wav2lip.pth"
    cache_dir: str = ".cache/lipsync"


@dataclass
class TrackingSettings:
    eye_enabled: bool = True
    drive_from_camera: bool = True
    camera_index: int = 0
    expression_smoothing: float = 0.35
    gaze_smoothing: float = 0.45


@dataclass
class IpcSettings:
    bind_address: str = "tcp://127.0.0.1:5555"
    pub_address: str = "tcp://127.0.0.1:5556"
    topic: str = "avatar"


@dataclass
class BiometricSettings:
    on_identity_match: str = "create_or_load_avatar"
    photo_field: str = "face_crop_path"


@dataclass
class TtsSettings:
    on_speech_start: str = "lipsync_stream"
    on_speech_end: str = "idle_expression"
    audio_sample_rate: int = 16000


@dataclass
class AvatarConfig:
    backend: str = "mock"
    identity_dir: str = "assets/avatars"
    default_fps: int = 30
    render_width: int = 1920
    render_height: int = 1080
    fullscreen: bool = True
    monitor_hint_inches: int = 40
    gagavatar: GAGAvatarSettings = field(default_factory=GAGAvatarSettings)
    lipsync: LipSyncSettings = field(default_factory=LipSyncSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    ipc: IpcSettings = field(default_factory=IpcSettings)
    biometric: BiometricSettings = field(default_factory=BiometricSettings)
    tts: TtsSettings = field(default_factory=TtsSettings)

    @property
    def identity_path(self) -> Path:
        return Path(self.identity_dir)


def _merge(section: dict[str, Any] | None, cls: type) -> Any:
    raw = section or {}
    allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in raw.items() if k in allowed})


def load_config(path: str | Path | None = None) -> AvatarConfig:
    """Carica YAML; se assente usa defaults sicuri (backend mock)."""
    cfg_path = Path(path) if path else Path("configs/avatar.yaml")
    data: dict[str, Any] = {}
    if cfg_path.is_file():
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    avatar = data.get("avatar") or {}
    return AvatarConfig(
        backend=avatar.get("backend", "mock"),
        identity_dir=avatar.get("identity_dir", "assets/avatars"),
        default_fps=int(avatar.get("default_fps", 30)),
        render_width=int(avatar.get("render_width", 1920)),
        render_height=int(avatar.get("render_height", 1080)),
        fullscreen=bool(avatar.get("fullscreen", True)),
        monitor_hint_inches=int(avatar.get("monitor_hint_inches", 40)),
        gagavatar=_merge(data.get("gagavatar"), GAGAvatarSettings),
        lipsync=_merge(data.get("lipsync"), LipSyncSettings),
        tracking=_merge(data.get("tracking"), TrackingSettings),
        ipc=_merge(data.get("ipc"), IpcSettings),
        biometric=_merge(data.get("biometric"), BiometricSettings),
        tts=_merge(data.get("tts"), TtsSettings),
    )
