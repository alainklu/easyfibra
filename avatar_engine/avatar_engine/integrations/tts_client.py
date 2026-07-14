"""Client verso il modulo di sintesi vocale (TTS) del sistema/orchestratore.

Il modulo avatar non sintetizza voce: consuma l'audio prodotto dal TTS
dell'orchestratore per guidare il lipsync realtime (vedi
:mod:`avatar_engine.lipsync.viseme_lipsync`) e per sapere quando mostrare lo
stato "sta parlando" (es. leggera animazione idle diversa, blendshape
"talking" attiva, ecc.).

L'interfaccia ``TtsAudioSource`` e' volutamente minimale (un iteratore di
``TtsAudioChunk``) cosi' da poter essere implementata sopra qualsiasi
meccanismo di trasporto usi il TTS del sistema (ZeroMQ qui di default, ma
anche gRPC, WebRTC, una coda condivisa in-process, ...) senza toccare il resto
della pipeline dell'avatar.
"""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from avatar_engine.config import IntegrationConfig
from avatar_engine.transport.protocol import TtsAudioChunkMessage
from avatar_engine.transport.zmq_bus import TtsAudioSubscriber


@dataclass
class TtsAudioChunk:
    samples: np.ndarray  # float32 mono, ampiezza in [-1, 1]
    sample_rate: int
    timestamp: float
    is_final: bool = False
    utterance_id: str | None = None


def encode_pcm_base64(samples: np.ndarray) -> str:
    """Codifica un array di sample float32 in base64 (usato dal lato produttore TTS)."""

    return base64.b64encode(np.asarray(samples, dtype=np.float32).tobytes()).decode("ascii")


def decode_pcm_base64(data: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), dtype=np.float32)


class TtsAudioSource(ABC):
    """Sorgente astratta di chunk audio TTS da consumare per il lipsync."""

    @abstractmethod
    def poll(self) -> TtsAudioChunk | None:
        """Ritorna il prossimo chunk disponibile, oppure ``None`` se non ce ne sono."""

    def __iter__(self) -> Iterator[TtsAudioChunk]:
        while True:
            chunk = self.poll()
            if chunk is not None:
                yield chunk


class ZmqTtsAudioSource(TtsAudioSource):
    """Implementazione di default: sottoscrive l'audio TTS via ZeroMQ.

    Assume che il modulo TTS dell'orchestratore pubblichi
    :class:`avatar_engine.transport.protocol.TtsAudioChunkMessage` sul topic
    configurato in :class:`avatar_engine.config.IntegrationConfig`. Se il TTS
    reale del sistema usa un protocollo diverso, e' sufficiente scrivere un
    piccolo bridge che traduca i suoi messaggi in ``TtsAudioChunkMessage`` e
    li pubblichi sullo stesso endpoint/topic.
    """

    def __init__(self, config: IntegrationConfig | None = None) -> None:
        self.config = config or IntegrationConfig()
        self._subscriber = TtsAudioSubscriber(
            self.config.tts_audio_sub_endpoint, topics=[self.config.tts_topic]
        )

    def poll(self) -> TtsAudioChunk | None:
        result = self._subscriber.recv()
        if result is None:
            return None
        _topic, message = result
        return _to_chunk(message)

    def close(self) -> None:
        self._subscriber.close()

    def __enter__(self) -> "ZmqTtsAudioSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class InProcessTtsAudioSource(TtsAudioSource):
    """Sorgente in-process: utile quando l'orchestratore e l'avatar engine
    vivono nello stesso processo Python e si vuole evitare l'overhead di ZMQ
    per l'audio (che e' il canale a piu' alta frequenza della pipeline).

    L'orchestratore chiama ``push(chunk)`` per ogni chunk audio prodotto dal
    TTS; il loop di animazione dell'avatar chiama ``poll()``.
    """

    def __init__(self, max_queue_size: int = 64) -> None:
        from collections import deque

        self._queue: "deque[TtsAudioChunk]" = deque(maxlen=max_queue_size)

    def push(self, chunk: TtsAudioChunk) -> None:
        self._queue.append(chunk)

    def poll(self) -> TtsAudioChunk | None:
        if not self._queue:
            return None
        return self._queue.popleft()


def _to_chunk(message: TtsAudioChunkMessage) -> TtsAudioChunk:
    return TtsAudioChunk(
        samples=decode_pcm_base64(message.pcm_base64),
        sample_rate=message.sample_rate,
        timestamp=message.timestamp,
        is_final=message.is_final,
        utterance_id=message.utterance_id,
    )
