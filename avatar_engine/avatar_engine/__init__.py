"""avatar_engine: modulo avatar 3D real-time per umanoidi interattivi.

Il modulo e' organizzato in sotto-package indipendenti e testabili:

- ``capture``      -> acquisizione immagine/volto dalla telecamera
- ``generation``   -> backend di generazione avatar 3D (GAGAvatar, SplattingAvatar, mock)
- ``animation``    -> stato dell'avatar, filtri di smoothing, head-pose "follow", gaze, espressioni
- ``lipsync``      -> sincronizzazione labiale realtime (viseme) e offline (Wav2Lip)
- ``integrations`` -> client verso il sistema di riconoscimento biometrico e il TTS
- ``transport``    -> protocollo dei messaggi e bus ZeroMQ (Python <-> Unity o Python puro)
- ``rendering``    -> backend di rendering (bridge Unity via ZMQ, viewer 3DGS Python puro)

Il punto di ingresso applicativo e' :class:`avatar_engine.pipeline.AvatarPipeline`,
pensato per essere istanziato e guidato dall'orchestratore Python del sistema.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("avatar-engine")
except PackageNotFoundError:  # pragma: no cover - modulo non installato come package
    __version__ = "0.1.0-dev"

__all__ = ["__version__"]
