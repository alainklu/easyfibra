"""Bus di comunicazione ZeroMQ tra il processo Python (orchestratore/avatar engine)
e i renderer (Unity via plugin ZMQ, oppure un viewer Python puro per il 3DGS).

Pattern usati:

- ``StatePublisher``/``StateSubscriber``: PUB/SUB per lo stato dell'avatar (alta frequenza).
- ``ControlPublisher``/``ControlSubscriber``: PUB/SUB per i comandi di controllo.
- ``EventsPusher``/``EventsCollector``: PUSH/PULL per la telemetria dal renderer al Python.

Tutte le classi sono context-manager (``with ... as bus:``) e chiudono
correttamente socket e contesto ZMQ.
"""

from __future__ import annotations

import logging
from typing import Generic, TypeVar

import zmq

from avatar_engine.transport.protocol import (
    AvatarStateMessage,
    BiometricIdentityMessage,
    ControlCommand,
    EventMessage,
    TtsAudioChunkMessage,
    decode_message,
    encode_message,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class _Publisher(Generic[T]):
    """Wrapper generico su un socket ZMQ PUB che invia messaggi con topic."""

    def __init__(self, endpoint: str, message_cls: type[T], *, context: zmq.Context | None = None):
        self._owns_context = context is None
        self.context = context or zmq.Context.instance()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 1000)
        self.socket.bind(endpoint)
        self.message_cls = message_cls
        self.endpoint = self.resolved_endpoint

    @property
    def resolved_endpoint(self) -> str:
        """Endpoint effettivo dopo il bind (utile con ``tcp://127.0.0.1:*``)."""

        return self.socket.getsockopt(zmq.LAST_ENDPOINT).decode("utf-8")

    def send(self, message: T, topic: str) -> None:
        frames = encode_message(message, topic)  # type: ignore[arg-type]
        self.socket.send_multipart(frames)

    def close(self) -> None:
        self.socket.close()
        if self._owns_context:
            pass  # il contesto condiviso (Context.instance()) non va terminato qui

    def __enter__(self) -> "_Publisher[T]":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _Subscriber(Generic[T]):
    """Wrapper generico su un socket ZMQ SUB che riceve messaggi con topic."""

    def __init__(
        self,
        endpoint: str,
        message_cls: type[T],
        topics: list[str] | None = None,
        *,
        context: zmq.Context | None = None,
        recv_timeout_ms: int = 1000,
    ):
        self._owns_context = context is None
        self.context = context or zmq.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
        self.socket.connect(endpoint)
        self.message_cls = message_cls
        for topic in topics or [""]:
            self.socket.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))

    def recv(self) -> tuple[str, T] | None:
        """Riceve un messaggio, oppure ``None`` se scatta il timeout di ricezione."""

        try:
            frames = self.socket.recv_multipart()
        except zmq.Again:
            return None
        return decode_message(frames, self.message_cls)  # type: ignore[arg-type]

    def close(self) -> None:
        self.socket.close()

    def __enter__(self) -> "_Subscriber[T]":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __iter__(self) -> "_Subscriber[T]":
        return self

    def __next__(self) -> tuple[str, T]:
        while True:
            result = self.recv()
            if result is not None:
                return result


class StatePublisher(_Publisher[AvatarStateMessage]):
    def __init__(self, endpoint: str, **kwargs: object):
        super().__init__(endpoint, AvatarStateMessage, **kwargs)  # type: ignore[arg-type]


class StateSubscriber(_Subscriber[AvatarStateMessage]):
    def __init__(self, endpoint: str, topics: list[str] | None = None, **kwargs: object):
        super().__init__(endpoint, AvatarStateMessage, topics, **kwargs)  # type: ignore[arg-type]


class ControlPublisher(_Publisher[ControlCommand]):
    def __init__(self, endpoint: str, **kwargs: object):
        super().__init__(endpoint, ControlCommand, **kwargs)  # type: ignore[arg-type]


class ControlSubscriber(_Subscriber[ControlCommand]):
    def __init__(self, endpoint: str, topics: list[str] | None = None, **kwargs: object):
        super().__init__(endpoint, ControlCommand, topics, **kwargs)  # type: ignore[arg-type]


class TtsAudioSubscriber(_Subscriber[TtsAudioChunkMessage]):
    """Sottoscrive i chunk audio pubblicati dal modulo TTS dell'orchestratore."""

    def __init__(self, endpoint: str, topics: list[str] | None = None, **kwargs: object):
        super().__init__(endpoint, TtsAudioChunkMessage, topics, **kwargs)  # type: ignore[arg-type]


class BiometricSubscriber(_Subscriber[BiometricIdentityMessage]):
    """Sottoscrive gli eventi di identificazione pubblicati dal modulo biometrico."""

    def __init__(self, endpoint: str, topics: list[str] | None = None, **kwargs: object):
        super().__init__(endpoint, BiometricIdentityMessage, topics, **kwargs)  # type: ignore[arg-type]


class EventsPusher:
    """Socket PUSH usato dal renderer per riportare eventi/telemetria al Python."""

    def __init__(self, endpoint: str, *, context: zmq.Context | None = None):
        self.context = context or zmq.Context.instance()
        self.socket = self.context.socket(zmq.PUSH)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(endpoint)

    def send(self, event: EventMessage) -> None:
        self.socket.send(event.to_bytes())

    def close(self) -> None:
        self.socket.close()

    def __enter__(self) -> "EventsPusher":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class EventsCollector:
    """Socket PULL usato dal processo Python per raccogliere eventi dal renderer."""

    def __init__(self, endpoint: str, *, context: zmq.Context | None = None, recv_timeout_ms: int = 1000):
        self.context = context or zmq.Context.instance()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
        self.socket.bind(endpoint)
        self.endpoint = self.socket.getsockopt(zmq.LAST_ENDPOINT).decode("utf-8")

    def recv(self) -> EventMessage | None:
        try:
            raw = self.socket.recv()
        except zmq.Again:
            return None
        return EventMessage.from_bytes(raw)

    def close(self) -> None:
        self.socket.close()

    def __enter__(self) -> "EventsCollector":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
