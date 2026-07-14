"""Server ZeroMQ del modulo avatar.

Gira in un thread separato dall'engine di rendering:
- socket REP per i comandi (risposta sincrona all'orchestratore)
- socket PUB per gli eventi e lo stato periodico
- socket PULL per lo stream PCM dal TTS (lip-sync real-time)

I comandi vengono delegati a callback registrate dall'engine, cosi il
server non conosce i dettagli di animazione/rendering.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import numpy as np

from avatar_module.comm import protocol
from avatar_module.config import CommConfig

logger = logging.getLogger(__name__)

CommandHandler = Callable[[dict[str, Any]], dict[str, Any]]
AudioHandler = Callable[[np.ndarray, int, bool], None]


class CommServer:
    def __init__(self, config: CommConfig):
        self._config = config
        self._handlers: dict[str, CommandHandler] = {}
        self._audio_handler: AudioHandler | None = None
        self._running = False
        self._threads: list[threading.Thread] = []
        self._context = None
        self._pub_socket = None
        self._pub_lock = threading.Lock()

    def register(self, cmd: str, handler: CommandHandler) -> None:
        if cmd not in protocol.VALID_COMMANDS:
            raise ValueError(f"Comando non nel protocollo: {cmd!r}")
        self._handlers[cmd] = handler

    def register_audio(self, handler: AudioHandler) -> None:
        self._audio_handler = handler

    def start(self) -> None:
        import zmq

        self._context = zmq.Context.instance()
        self._pub_socket = self._context.socket(zmq.PUB)
        self._pub_socket.bind(self._config.event_bind)
        self._running = True
        for name, target in (
            ("comm-commands", self._command_loop),
            ("comm-audio", self._audio_loop),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        logger.info(
            "CommServer avviato: cmd=%s events=%s audio=%s",
            self._config.command_bind,
            self._config.event_bind,
            self._config.audio_bind,
        )

    def stop(self) -> None:
        self._running = False
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()
        if self._pub_socket is not None:
            self._pub_socket.close(0)
            self._pub_socket = None

    def publish(self, event: str, data: dict[str, Any] | None = None) -> None:
        if self._pub_socket is None:
            return
        message = protocol.Event(event=event, data=data or {})
        with self._pub_lock:
            self._pub_socket.send_multipart(message.to_multipart())

    # -- Loop interni -----------------------------------------------------------

    def _command_loop(self) -> None:
        import zmq

        socket = self._context.socket(zmq.REP)
        socket.bind(self._config.command_bind)
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        try:
            while self._running:
                if not dict(poller.poll(timeout=200)):
                    continue
                raw = socket.recv()
                socket.send(self._dispatch(raw))
        finally:
            socket.close(0)

    def _dispatch(self, raw: bytes) -> bytes:
        try:
            command = protocol.parse_command(raw)
        except ValueError as exc:
            return protocol.error(str(exc))
        handler = self._handlers.get(command.cmd)
        if handler is None:
            return protocol.error(f"Comando non gestito: {command.cmd}")
        try:
            result = handler(command.args) or {}
            return protocol.ok(**result)
        except Exception as exc:
            logger.exception("Errore nel comando %s", command.cmd)
            return protocol.error(f"{type(exc).__name__}: {exc}")

    def _audio_loop(self) -> None:
        import zmq

        socket = self._context.socket(zmq.PULL)
        socket.bind(self._config.audio_bind)
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        try:
            while self._running:
                if not dict(poller.poll(timeout=200)):
                    continue
                parts = socket.recv_multipart()
                if self._audio_handler is None:
                    continue
                try:
                    header, payload = protocol.parse_audio_frame(parts)
                    dtype = np.dtype(header.get("dtype", "int16"))
                    pcm = np.frombuffer(payload, dtype=dtype)
                    self._audio_handler(
                        pcm,
                        int(header.get("sample_rate", 16000)),
                        bool(header.get("final", False)),
                    )
                except Exception:
                    logger.exception("Frame audio non valido, ignorato")
        finally:
            socket.close(0)


def start_state_publisher(
    server: CommServer, get_state: Callable[[], dict], hz: float
) -> threading.Thread:
    """Pubblica periodicamente lo snapshot dello stato sul canale eventi."""

    def loop() -> None:
        interval = 1.0 / max(0.1, hz)
        while server._running:
            server.publish("state", get_state())
            time.sleep(interval)

    thread = threading.Thread(target=loop, name="state-publisher", daemon=True)
    thread.start()
    return thread
