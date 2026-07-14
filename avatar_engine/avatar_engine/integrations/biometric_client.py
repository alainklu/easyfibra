"""Client verso il modulo di riconoscimento biometrico del sistema/orchestratore.

Consuma gli eventi di identificazione (persona riconosciuta/non riconosciuta,
posizione nel campo visivo) per:
- caricare/attivare l'avatar corretto quando un cliente noto viene riconosciuto
  (``on_identity`` con ``load_avatar``);
- orientare lo sguardo dell'avatar verso la persona (``track_x``/``track_y``);
- eventualmente avviare l'enrollment (generazione avatar da foto) per un
  nuovo cliente non ancora noto al sistema.

Come per il TTS, l'interfaccia e' astratta rispetto al trasporto: l'implementazione
di default usa ZeroMQ, ma puo' essere sostituita con qualunque meccanismo usi
il modulo biometrico reale del sistema.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from avatar_engine.config import IntegrationConfig
from avatar_engine.transport.protocol import BiometricIdentityMessage
from avatar_engine.transport.zmq_bus import BiometricSubscriber


@dataclass
class BiometricIdentity:
    timestamp: float
    person_id: str | None
    confidence: float
    is_known: bool
    display_name: str | None = None
    track_position: tuple[float, float] | None = None  # (x, y) normalizzato in [-1, 1]


class BiometricIdentitySource(ABC):
    @abstractmethod
    def poll(self) -> BiometricIdentity | None:
        """Ritorna il prossimo evento di identificazione, oppure ``None``."""

    def __iter__(self) -> Iterator[BiometricIdentity]:
        while True:
            identity = self.poll()
            if identity is not None:
                yield identity


class ZmqBiometricIdentitySource(BiometricIdentitySource):
    def __init__(self, config: IntegrationConfig | None = None) -> None:
        self.config = config or IntegrationConfig()
        self._subscriber = BiometricSubscriber(
            self.config.biometric_sub_endpoint, topics=[self.config.biometric_topic]
        )

    def poll(self) -> BiometricIdentity | None:
        result = self._subscriber.recv()
        if result is None:
            return None
        _topic, message = result
        return _to_identity(message)

    def close(self) -> None:
        self._subscriber.close()

    def __enter__(self) -> "ZmqBiometricIdentitySource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _to_identity(message: BiometricIdentityMessage) -> BiometricIdentity:
    track_position = None
    if message.track_x is not None and message.track_y is not None:
        track_position = (message.track_x, message.track_y)
    return BiometricIdentity(
        timestamp=message.timestamp,
        person_id=message.person_id,
        confidence=message.confidence,
        is_known=message.is_known,
        display_name=message.display_name,
        track_position=track_position,
    )
