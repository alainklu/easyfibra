"""Caricamento e validazione configurazione di sistema."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _expand_env(value: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        return os.environ.get(key, "")

    return _ENV_PATTERN.sub(replacer, value)


def _expand_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _expand_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_dict(v) for v in obj]
    if isinstance(obj, str):
        return _expand_env(obj)
    return obj


class ZmqConfig(BaseModel):
    subscribe: list[str] = Field(default_factory=list)
    publish: list[str] = Field(default_factory=list)


class GagAvatarConfig(BaseModel):
    repo_path: str = "~/GAGAvatar"
    model_path: str = "~/GAGAvatar/assets/GAGAvatar.pt"
    device: str = "cuda"
    focal_length: float = 12.0


class LipSyncConfig(BaseModel):
    engine: str = "wav2lip"
    quality: str = "improved"
    package: str = "wyn-wav2lip"


class FaceTrackingConfig(BaseModel):
    enabled: bool = True
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5


class EyeTrackingConfig(BaseModel):
    enabled: bool = True
    gaze_smoothing: float = 0.3


class AvatarModuleConfig(BaseModel):
    enabled: bool = True
    engine: str = "gagavatar"
    gagavatar: GagAvatarConfig = Field(default_factory=GagAvatarConfig)
    lip_sync: LipSyncConfig = Field(default_factory=LipSyncConfig)
    face_tracking: FaceTrackingConfig = Field(default_factory=FaceTrackingConfig)
    eye_tracking: EyeTrackingConfig = Field(default_factory=EyeTrackingConfig)
    zmq: ZmqConfig = Field(default_factory=ZmqConfig)


class TtsModuleConfig(BaseModel):
    enabled: bool = True
    engine: str = "pyttsx3"
    zmq: ZmqConfig = Field(default_factory=ZmqConfig)


class BiometricsModuleConfig(BaseModel):
    enabled: bool = True
    face_recognition: bool = True
    liveness_check: bool = False
    zmq: ZmqConfig = Field(default_factory=ZmqConfig)


class ModulesConfig(BaseModel):
    avatar: AvatarModuleConfig = Field(default_factory=AvatarModuleConfig)
    tts: TtsModuleConfig = Field(default_factory=TtsModuleConfig)
    biometrics: BiometricsModuleConfig = Field(default_factory=BiometricsModuleConfig)


class DisplayConfig(BaseModel):
    width: int = 3840
    height: int = 2160
    fullscreen: bool = True
    fps_target: int = 30


class CameraConfig(BaseModel):
    device_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


class OrchestratorConfig(BaseModel):
    log_level: str = "INFO"
    control_endpoint: str = "tcp://127.0.0.1:5555"
    event_bus_endpoint: str = "tcp://127.0.0.1:5556"


class PathsConfig(BaseModel):
    data_dir: str = "./data"
    avatars_dir: str = "./data/avatars"
    audio_dir: str = "./data/audio"
    cache_dir: str = "./data/cache"


class SystemConfig(BaseModel):
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    modules: ModulesConfig = Field(default_factory=ModulesConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def load_config(path: str | Path | None = None) -> SystemConfig:
    config_path = Path(path or os.environ.get("HUMANOID_CONFIG", "config/system.yaml"))
    if not config_path.exists():
        return SystemConfig()

    with config_path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    expanded = _expand_dict(raw)
    config = SystemConfig.model_validate(expanded)

    for attr in ("data_dir", "avatars_dir", "audio_dir", "cache_dir"):
        Path(getattr(config.paths, attr)).mkdir(parents=True, exist_ok=True)

    return config
