"""Configurazione centralizzata del modulo avatar.

Tutte le impostazioni sono raggruppate in dataclass immutabili (``frozen=True``)
cosi' da poter essere condivise in sicurezza tra thread/processi e serializzate
facilmente in JSON/YAML dall'orchestratore del sistema.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class ZmqConfig:
    """Endpoint del bus ZeroMQ usato per la comunicazione Python <-> Unity/renderer."""

    # PUB/SUB: lo stato dell'avatar (pose, sguardo, blendshape, viseme) viene
    # pubblicato ad alta frequenza (30-60 Hz) dal processo Python verso i renderer.
    state_pub_endpoint: str = "tcp://127.0.0.1:5556"
    # PUB/SUB: canale di controllo (comandi: enroll, load_avatar, speak, set_expression...)
    control_pub_endpoint: str = "tcp://127.0.0.1:5557"
    # PUSH/PULL o PUB usato dai renderer per riportare eventi/telemetria al Python
    # (es. "avatar caricato", "frame renderizzato", errori del viewer Unity).
    events_pull_endpoint: str = "tcp://127.0.0.1:5558"
    topic_state: str = "avatar/state"
    topic_control: str = "avatar/control"
    topic_events: str = "avatar/events"


@dataclass(frozen=True)
class CameraConfig:
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    # Se True, applica un mirror orizzontale (comportamento "specchio" per l'utente).
    mirror: bool = True


@dataclass(frozen=True)
class DisplayConfig:
    """Parametri legati al monitor 40" su cui viene mostrato l'avatar."""

    width_px: int = 3840
    height_px: int = 2160
    diagonal_inches: float = 40.0
    target_fps: int = 60
    fullscreen: bool = True


@dataclass(frozen=True)
class AnimationConfig:
    # Frequenza del loop di animazione (head-pose / gaze / espressioni).
    control_hz: float = 60.0
    # Parametri del filtro One-Euro usato per stabilizzare pose/gaze (vedi animation/filters.py).
    smoothing_min_cutoff: float = 1.0
    smoothing_beta: float = 0.3
    smoothing_d_cutoff: float = 1.0
    # Se True, la testa dell'avatar segue la persona rilevata dalla telecamera.
    follow_enabled: bool = True
    # Se True, l'avatar segue con lo sguardo la persona rilevata.
    gaze_tracking_enabled: bool = True
    # Limiti (in gradi) applicati ai movimenti della testa per evitare pose innaturali.
    max_yaw_deg: float = 45.0
    max_pitch_deg: float = 25.0
    max_roll_deg: float = 15.0


@dataclass(frozen=True)
class LipsyncConfig:
    backend: Literal["viseme_realtime", "wav2lip"] = "viseme_realtime"
    sample_rate: int = 16000
    # Dimensione del buffer audio (ms) usato per calcolare l'ampiezza per il fallback realtime.
    frame_ms: int = 20
    # Guadagno applicato all'ampiezza RMS prima di mapparla su apertura bocca [0, 1].
    gain: float = 4.0
    wav2lip_checkpoint: Path | None = None
    wav2lip_quality: Literal["fast", "improved", "enhanced"] = "improved"


@dataclass(frozen=True)
class GenerationConfig:
    backend: Literal["mock", "gagavatar", "splatting_avatar"] = "mock"
    gagavatar_repo_path: Path | None = None
    gagavatar_checkpoint: Path | None = None
    splatting_avatar_repo_path: Path | None = None
    output_dir: Path = Path("./avatar_assets")
    device: Literal["cpu", "cuda"] = "cuda"


@dataclass(frozen=True)
class RenderingConfig:
    backend: Literal["unity_zmq", "python_gsplat", "null"] = "unity_zmq"


@dataclass(frozen=True)
class IntegrationConfig:
    """Endpoint verso i moduli esterni del sistema (biometria e TTS dell'orchestratore)."""

    biometric_sub_endpoint: str = "tcp://127.0.0.1:5570"
    biometric_topic: str = "biometric/identity"
    tts_audio_sub_endpoint: str = "tcp://127.0.0.1:5580"
    tts_topic: str = "tts/audio"


@dataclass(frozen=True)
class AvatarEngineConfig:
    zmq: ZmqConfig = field(default_factory=ZmqConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    animation: AnimationConfig = field(default_factory=AnimationConfig)
    lipsync: LipsyncConfig = field(default_factory=LipsyncConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    integration: IntegrationConfig = field(default_factory=IntegrationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @staticmethod
    def load(path: str | Path) -> "AvatarEngineConfig":
        """Carica una configurazione da file JSON, sovrascrivendo i default.

        Le chiavi mancanti nel file mantengono il valore di default della relativa
        sotto-configurazione, cosi' i file di config possono essere parziali.
        """

        data = json.loads(Path(path).read_text())
        sections: dict[str, Any] = {}
        section_types = {
            "zmq": ZmqConfig,
            "camera": CameraConfig,
            "display": DisplayConfig,
            "animation": AnimationConfig,
            "lipsync": LipsyncConfig,
            "generation": GenerationConfig,
            "rendering": RenderingConfig,
            "integration": IntegrationConfig,
        }
        for key, cls in section_types.items():
            if key in data:
                sections[key] = cls(**data[key])
        return AvatarEngineConfig(**sections)
